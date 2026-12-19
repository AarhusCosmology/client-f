"""acquisition.idle_points: extras for the ranks that wait while rank 0 trains, samples and draws (docs/idle_points.md).

Rank 0 draws extras beside a batch. At the start of the next acquisition every rank calls `collect`, and rank 0 gets
the extras evaluated so far, which take the place of as many points of that batch; after the batch every rank calls
`hand_out`, and rank 0 hands out the new ones, in contiguous slices cut between clusters, to the ranks `setup` chose:
none on rank 0's socket (keep_cores: socket), or none among the first `keep_cores` ranks of its node, whose cores are
its training's. A rank evaluates its slice one point at a time whenever it waits for rank 0
(utils/mpi_utils._idle_wait_for_master); it looks for rank 0's message between two points, so a broadcast waits at
most for the point in hand. Without the setting nothing here runs and the wait sleeps as before.
"""
import os
import time
from pathlib import Path

import numpy as np

from utils import mpi_utils
from utils.mpi_utils import _get_communicator, _split

_work = None          # this rank's extras (IdleWork), between two exchanges
_handed = {}          # rank 0: the extras it handed to each rank at the last hand-out
_handed_boost = False # rank 0: whether those were drawn beside a boost
_handed_group = 1     # rank 0: their clusters' size
_receivers = None     # rank 0: the ranks that are given extras (setup)


def keep_cores(setting):
    """acquisition.idle_points.keep_cores: "socket", an integer, or auto: TensorFlow's threads (TF_NUM_INTRAOP_THREADS,
    8 where it is not set, as hpc/submit_client.sh sets it)."""
    if setting == "socket":
        return setting
    if setting != "auto":
        return int(setting)
    try:
        return max(1, int(os.environ.get("TF_NUM_INTRAOP_THREADS", "") or 8))
    except ValueError:
        return 8


def placement():
    """This process's host and the sockets of the CPUs it may run on: None where that is not known (no
    os.sched_getaffinity, as on macOS, or no topology in /sys)."""
    from mpi4py import MPI

    sockets = None
    if hasattr(os, "sched_getaffinity"):
        found = set()
        for cpu in os.sched_getaffinity(0):
            try:
                found.add(int(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id").read_text()))
            except (OSError, ValueError):
                found = None
                break
        sockets = tuple(sorted(found)) if found else None
    return MPI.Get_processor_name(), sockets


def receivers(places, keep):
    """The ranks given extras. `places` holds every rank's (host, sockets) in rank order (`placement`).

    keep "socket": every rank on another host than rank 0, or on its host and another socket. A rank of rank 0's host
    that may run on more than one socket, or on one not known, raises: it could move onto rank 0's socket whenever a
    core there is free. An integer: every rank but the first `keep` of rank 0's host, rank 0 among them."""
    host0 = places[0][0]
    if keep == "socket":
        loose = [rank for rank, (host, sockets) in enumerate(places)
                 if host == host0 and (not sockets or len(sockets) != 1)]
        if loose:
            shown = ", ".join(str(rank) for rank in loose[:8]) + (", ..." if len(loose) > 8 else "")
            raise RuntimeError(
                f"acquisition.idle_points.keep_cores socket: ranks {shown} of rank 0's node are not bound to one "
                "socket, and the extras would move onto rank 0's. Launch with mpirun --map-by core --bind-to socket "
                "(hpc/submit_client.sh: MPI_LAUNCHER; docs/idle_points.md), or set keep_cores to a number of ranks")
        socket0 = places[0][1][0]
        return [rank for rank, (host, sockets) in enumerate(places) if host != host0 or sockets[0] != socket0]
    kept = [rank for rank, (host, _) in enumerate(places) if host == host0][:max(1, int(keep))]
    return [rank for rank in range(len(places)) if rank not in kept]


def whole_clusters(record):
    """Which of the points `collect` returned belong to whole clusters: a rank's slice starts at a cluster
    (hand_out), so of the n points it evaluated the first n // group * group do. In collect's order."""
    group = max(1, int(record.get("group", 1)))
    masks = [np.arange(r["evaluated"]) < r["evaluated"] // group * group
             for _, r in sorted(record["per_rank"].items())]
    return np.concatenate(masks) if masks else np.zeros(0, bool)


def shuffled(points, group, rng):
    """`points` with their whole clusters of `group` in random order, a last shorter one last: a gap that does not
    reach every slice then leaves out none of the modes more than the others."""
    points = np.asarray(points)
    group = max(1, int(group))
    n = len(points) // group
    order = (rng.permutation(n)[:, None] * group + np.arange(group)).ravel()
    return points[np.concatenate([order, np.arange(n * group, len(points))]).astype(int)]


class IdleWork:
    """A rank's extras, evaluated one at a time by `step` while it waits for rank 0."""

    def __init__(self, points, evaluate, journal, stage):
        self.points, self.evaluate, self.journal, self.stage = points, evaluate, journal, stage
        self.done, self.values, self.failures = 0, [], []
        self.seconds = 0.0           # spent evaluating
        self.last = 0.0              # the duration of the last point
        self.woken = []              # (release, the duration of the point in hand) each time rank 0 called during it

    def step(self):
        """Evaluate the next extra; False when there is none left."""
        if self.done >= len(self.points):
            return False
        x = self.points[self.done]
        previous = None if self.journal is None else self.journal.stage
        if self.journal is not None:
            self.journal.stage = self.stage
        started = time.monotonic()
        try:
            self.values.append(np.asarray(self.evaluate(x), float).reshape(-1))
        except Exception as error:    # an extra is optional: it is left out, and rank 0 reports it
            self.values.append(None)
            self.failures.append(f"{type(error).__name__}: {str(error)[:300]}")
        finally:
            if self.journal is not None:
                self.journal.stage = previous
        self.last = time.monotonic() - started
        self.seconds += self.last
        self.done += 1
        return True

    def called(self, release=0):
        """Rank 0's message `release` (mpi_utils._RELEASES, the same broadcast on every worker) came while a point was
        evaluated: the broadcast waited at most that long for this rank."""
        self.woken.append((int(release), self.last))

    def report(self):
        return dict(points=np.asarray(self.points[:self.done]), values=self.values, failures=self.failures,
                    seconds=self.seconds, woken=self.woken)


def setup(setting):
    """Every rank, once before the loop: which ranks get extras. Returns how many do (on every rank; 0 without MPI).
    Raises on every rank where `receivers` refuses the placement."""
    global _receivers
    comm = _get_communicator()
    if comm is None or comm.Get_size() < 2:
        return 0

    mpi_utils.bcast_idle(None)              # the workers sleep until rank 0 is here, not spin in the gather
    places = comm.gather(placement(), root=0)
    told = None
    if comm.Get_rank() == 0:
        try:
            _receivers = receivers(places, keep_cores(setting))
            told = len(_receivers)
        except RuntimeError as error:
            told = str(error)
    told = comm.bcast(told, root=0)
    if isinstance(told, str):
        raise RuntimeError(told)
    return int(told)


def gap_waits(woken):
    """Rank 0's wait for points in hand in one gap, from every rank's (release, seconds) of `IdleWork.woken`: a
    broadcast waits for the slowest rank's point in hand, so the gap's wait is at most the sum, over the broadcasts that
    found a rank in the middle of a point, of the longest such point. Returns (how many broadcasts waited, the longest
    wait, the sum)."""
    longest = {}
    for release, seconds in woken:
        longest[release] = max(float(seconds), longest.get(release, 0.0))
    return len(longest), max(longest.values(), default=0.0), float(sum(longest.values()))


def collect():
    """Every rank, at the start of an acquisition, before the batch is drawn, and once after the loop: rank 0
    collects the extras evaluated since the last hand-out. The workers go on with them until rank 0 is here
    (bcast_idle). Returns on rank 0 (points, values, record), rank by rank, values as rows of the evaluator (None for a
    failed one), record["boost"] whether they were drawn beside a boost and record["group"] their clusters' size
    (whole_clusters); None elsewhere."""
    global _work, _handed
    comm = _get_communicator()
    mpi_utils.bcast_idle(None)
    mine = None if _work is None else _work.report()
    _work = None
    mpi_utils.set_idle_work(None)
    gathered = comm.gather(mine, root=0)
    if comm.Get_rank() != 0:
        return None
    handed, _handed = _handed, {}
    group = _handed_group
    reports = {rank: r for rank, r in enumerate(gathered) if r is not None}
    collected = [r["points"] for r in reports.values() if len(r["points"])]
    values = [v for r in reports.values() for v in r["values"]]
    waits, longest_wait, waited = gap_waits(w for r in reports.values() for w in r["woken"])
    record = dict(handed=int(sum(handed.values())), evaluated=len(values),
                  completed=sum(1 for v in values if v is not None), boost=_handed_boost,
                  failed=sum(len(r["failures"]) for r in reports.values()),
                  failures=[f for r in reports.values() for f in r["failures"]][:5],
                  ranks=len(handed), ranks_evaluating=sum(1 for r in reports.values() if len(r["points"])),
                  seconds=float(sum(r["seconds"] for r in reports.values())),
                  waits=waits, longest_wait=longest_wait, waited=waited, group=int(group),
                  per_rank={int(rank): dict(handed=int(handed.get(rank, 0)), evaluated=len(r["values"]),
                                            seconds=round(float(r["seconds"]), 2)) for rank, r in reports.items()})
    return (np.concatenate(collected) if collected else np.empty((0, 0))), values, record


def hand_out(points, group, stage, evaluate, journal, boost=False):
    """Every rank, after a batch is evaluated: rank 0 hands `points` (rank 0's; None elsewhere, or None to hand out
    nothing) to the receiving ranks in slices cut between groups of `group`; `boost`: they were drawn beside a boost,
    and only a boost counts them in place of its points (client.count_idle_points). Returns on rank 0 the number
    handed out."""
    global _work, _handed, _handed_boost, _handed_group
    comm = _get_communicator()
    master = comm.Get_rank() == 0
    if master:
        slices = [None] * comm.Get_size()
        _handed, _handed_boost, _handed_group = {}, bool(boost), max(1, int(group))
        if points is not None and len(points) and _receivers:
            for rank, share in zip(_receivers, _split(np.asarray(points), len(_receivers), group)):
                slices[rank] = share
                _handed[rank] = len(share)
    local = comm.scatter(slices if master else None, root=0)
    if local is not None and len(local):
        _work = IdleWork(local, evaluate, journal, stage)
        mpi_utils.set_idle_work(_work)
    return int(sum(_handed.values())) if master else None
