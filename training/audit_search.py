"""The climbs of the audit's searches divided among the MPI ranks (`acquisition.audit.search_ranks`).

A search of the audit (training/audit.py, find_maxima) climbs from some hundred starts per
parameter on rank 0 while the other ranks wait. Each start climbs on its own (climb_starts), so
the starts can be shared out. With the key, rank 0 draws the starts as before, keeps one share and sends the others to
worker ranks, each of which climbs its share at one TensorFlow thread and sends back where the
climbs ended. Rank 0 then evaluates the end points, merges them into maxima and goes on as before.

What stays on rank 0: the draw of the starts (the generator's stream is unchanged), the network's
values at the end points, the merging, the chain search and every fine-tune. The workers hold a
copy of the network read from a file rank 0 writes once per audit (the run directory, which every
rank sees, as for training.members), and get the current weights with every search.

The end points are those of the search on rank 0 alone up to rounding: a matrix product can round
differently when the rows it is given are different ones. docs/audit_optima.md has the measurement.
"""
import time
from pathlib import Path

import numpy as np

SEARCH_TAG = 7321          # rank 0 -> a worker: its share of a search, or None
SEARCH_RESULT_TAG = 7322   # a worker -> rank 0: where its climbs ended
# A share smaller than this is not worth a rank: a worker traces the ascent anew for every search
# (about a second), and the weights are sent to it.
MIN_STARTS = 128
ALL = -1                   # search_ranks: all

_HELD = {}                 # this process's copy of the audited network, and of the region


def shares(n_starts, ranks, minimum=MIN_STARTS):
    """The starts' rows in as many consecutive parts as ranks take part: at most `ranks`, and
    as many as leave each at least `minimum` starts. The first part is rank 0's."""
    parts = max(1, min(int(ranks), int(n_starts) // int(minimum)))
    return np.array_split(np.arange(n_starts), parts)


def climb_share(task):
    """One rank's share of a search (on a worker): its result, with `end` or `error`."""
    started = time.monotonic()
    out = dict(rank=task.get("rank", 0))
    try:
        from utils.devices import set_up_tensorflow

        out["device"] = set_up_tensorflow(task.get("device", "cpu"), task.get("threads"))
        import tensorflow as tf

        from model.network import load_model
        from training.audit import climb_starts

        out["threads"] = int(tf.config.threading.get_intra_op_parallelism_threads())
        if _HELD.get("model") != (task["model_path"], task["token"]):
            _HELD.clear()
            _HELD.update(model=(task["model_path"], task["token"]), network=load_model(task["model_path"]))
        network = _HELD["network"]
        network.set_weights(task["weights"])
        project = None
        if task.get("region_path") is not None:
            if _HELD.get("region") != task["region_path"]:
                from sampling.region import Region

                _HELD.update(region=task["region_path"], projector=Region.load(Path(task["region_path"])))
            project = _HELD["projector"].project_unit
        out["end"] = climb_starts(network, task["start"], task["lower"], task["upper"], steps=task["steps"],
                                  learning_rate=task["learning_rate"], project=project)
    except Exception as error:                    # rank 0 then climbs this share itself
        out["error"] = f"{type(error).__name__}: {error}"
    out["seconds"] = time.monotonic() - started
    return out


def serve(comm):
    """A worker's part of one search: wait (asleep) for rank 0's message; climb the share it
    holds, if any, and send back where the climbs ended."""
    from training.members import receive

    task = receive(comm, 0, SEARCH_TAG)
    if task is None:
        return None
    task["rank"] = comm.Get_rank()
    result = climb_share(task)
    comm.send(result, dest=0, tag=SEARCH_RESULT_TAG)
    return result


class RankSearch:
    """find_maxima's `ascend` on rank 0: the climbs of a search shared among the ranks.

    comm : the communicator; its workers wait in the audit's collective (client.audit_network).
    model_path : where the audited network is written for the workers, once per audit (close()
        removes it).
    announce() : wakes the workers for a search (they then call serve).
    limit : acquisition.audit.search_ranks: ALL, or the most ranks that take part, rank 0 included.
    region_path : the file of the region whose project_unit the searches use (a boost iteration
        with acquisition.boost.region), or None. A search with a projection and no such file is
        climbed on rank 0.
    worker(rank) : {device, threads} of a worker's TensorFlow, used if this is its first use of it.

    used : one record per search (starts, ranks, seconds, and the ranks whose share failed).
    """

    def __init__(self, comm, model_path, announce, limit=ALL, region_path=None, worker=None, log=print):
        self.comm, self.model_path, self.announce = comm, Path(model_path), announce
        self.limit = comm.Get_size() if limit == ALL else max(1, min(int(limit), comm.Get_size()))
        self.region_path = None if region_path is None else str(region_path)
        self.worker = worker or (lambda rank: dict(device="cpu", threads=1))
        self.log = log
        self.token = None
        self.used = []
        self._told = self._warned = False

    def __call__(self, model, start, lower, upper, steps=400, learning_rate=0.02, project=None):
        from training.audit import climb_starts
        from training.members import receive

        begun = time.monotonic()
        start = np.clip(start, 0.0, 1.0).astype(np.float32)
        parts = shares(len(start), self.limit)
        if len(parts) < 2 or (project is not None and self.region_path is None):
            self.used.append(dict(starts=len(start), ranks=1))
            return climb_starts(model, start, lower, upper, steps=steps, learning_rate=learning_rate, project=project)
        if self.token is None:
            from run.storage import save_model

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            save_model(model, self.model_path)
            self.token = time.time_ns()
        weights = model.get_weights()
        tasks = [None] * self.comm.Get_size()
        for rank in range(1, len(parts)):
            tasks[rank] = dict(self.worker(rank), start=start[parts[rank]], lower=np.asarray(lower, float),
                               upper=np.asarray(upper, float), steps=int(steps), learning_rate=float(learning_rate),
                               weights=weights, model_path=str(self.model_path), token=self.token,
                               region_path=None if project is None else self.region_path)
        # From the announcement on the workers wait for their message and then for rank 0 to take
        # their result: nothing here may fail before each of them has been heard.
        self.announce()
        for rank in range(1, self.comm.Get_size()):
            self.comm.send(tasks[rank], dest=rank, tag=SEARCH_TAG)
        end = np.empty_like(start)
        own_error = None
        try:
            end[parts[0]] = climb_starts(model, start[parts[0]], lower, upper, steps=steps,
                                         learning_rate=learning_rate, project=project)
        except Exception as error:
            own_error = error
        results = {rank: receive(self.comm, rank, SEARCH_RESULT_TAG) for rank in range(1, len(parts))}
        if own_error is not None:
            raise own_error
        failed, crowded = [], []
        for rank, result in results.items():
            if result.get("threads") != self.worker(rank).get("threads"):
                crowded.append((rank, result.get("threads")))
            if "error" in result:
                failed.append((rank, result["error"]))
                end[parts[rank]] = climb_starts(model, start[parts[rank]], lower, upper, steps=steps,
                                                learning_rate=learning_rate, project=project)
            else:
                end[parts[rank]] = result["end"]
        self.used.append(dict(starts=len(start), ranks=len(parts), seconds=time.monotonic() - begun,
                              **({"failed": [rank for rank, _ in failed]} if failed else {})))
        if not self._told:
            self._told = True
            self.log(f"   audit: the climbs of a search are shared among the ranks "
                     f"({len(start)} starts on {len(parts)} ranks)")
        if crowded and not self._warned:
            # TensorFlow already ran on that rank, with the threads it then had (0: every core
            # of the node). Many such ranks climbing at once crowd the node.
            self._warned = True
            self.log("   audit: WARNING: TensorFlow already ran on rank(s) "
                     + ", ".join(f"{rank} ({threads} threads)" for rank, threads in crowded[:8])
                     + (" ..." if len(crowded) > 8 else "")
                     + ", so their share of the search is not climbed at the threads asked for")
        if failed:
            self.log(f"   audit: the search's share failed on rank(s) {', '.join(str(r) for r, _ in failed)} "
                     f"and was climbed on rank 0 ({failed[0][1][:300]})")
        return end

    def most(self):
        """The most ranks a search of this audit used (1: every search was climbed on rank 0)."""
        return max((u["ranks"] for u in self.used), default=1)

    def close(self):
        """The workers' file of the network is removed."""
        if self.token is not None:
            self.model_path.unlink(missing_ok=True)
            self.token = None
