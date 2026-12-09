"""The memory mappings of rank 0, and a stop before a long run reaches the kernel's limit.

Every function TensorFlow compiles with XLA leaves memory mappings that are never given back
(a training, a sampler, each new batch shape), and Linux allows a process 65 530 of them by
default (vm.max_map_count). A job starts near 4000 and CLiENT adds 1400 to 2300 per iteration
(measured on a cluster in October 2026, `memory_regions` in logs/evaluations_<tag>.jsonl), so
one process reaches the limit after about 30 to 40 iterations. It then dies inside a training
with "LLVM compilation error: Cannot allocate memory" or a failed pthread_create() (a new
thread's stack is a mapping, and glibc reports the refusal as EAGAIN), while the node has
memory to spare: two of three 21-iteration runs with busy audits in October 2026 and three runs
of 29 to 42 iterations in November 2026. It would also explain the failed pthread_create() at
the 41st network of a run of the H0 advent calendar in December 2026, which has not been
confirmed from that job's journal.

A continued run is a new process and starts from zero, so the cure is to stop and continue.
The launcher therefore looks at the count each time CLiENT has committed an acquisition, the
one place where a job can end without anything to do again, and stops the job there once the
count is above the share CLIENT_MAPPINGS_STOP of the limit (0.9 when unset; 0 never stops).
At 0.9 about 6500 mappings are left, three iterations at the measured rates. The job ends as a
failed one, with the command that continues the run in its message: the run is not finished.
Where /proc is not there (macOS) nothing is counted and nothing stops.
"""
import os

STOP_SHARE = 0.9
LIMIT_FILE = "/proc/sys/vm/max_map_count"


class MappingLimit(RuntimeError):
    """Raised by the launcher on rank 0 to end a job whose mappings are near the limit."""


def regions():
    """Memory mappings of this process, or None where /proc is not there."""
    try:
        with open("/proc/self/maps") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return None


def limit():
    """The kernel's limit on a process's mappings (vm.max_map_count), or None where it cannot be read."""
    try:
        with open(LIMIT_FILE) as handle:
            value = int(handle.read().strip())
    except (OSError, ValueError):
        return None
    return value if value > 0 else None


def stop_share(environ=None):
    """CLIENT_MAPPINGS_STOP: the share of the limit above which the job stops, 0 for never; unset is STOP_SHARE."""
    text = ((os.environ if environ is None else environ).get("CLIENT_MAPPINGS_STOP") or "").strip()
    if not text:
        return STOP_SHARE
    share = float(text)
    if not 0 <= share < 1:
        raise ValueError(f"CLIENT_MAPPINGS_STOP needs 0 <= share < 1 (0: never stop), not {text!r}")
    return share


def problem(count, most, share):
    """Why the job should stop now, or None: `count` mappings against the limit `most`, at the share `share`.
    None when either number is not known or the share is 0."""
    if count is None or most is None or not share:
        return None
    if count <= share * most:
        return None
    return (f"this process holds {count} memory mappings, more than {share:g} of the {most} the kernel allows "
            "(vm.max_map_count). Compilations leave them and none is given back, so a later training would fail with "
            "'Cannot allocate memory'. The job stops here, where all it has evaluated is committed and nothing is to do "
            "again: continue the run in a new job, which starts from zero (CLIENT_MAPPINGS_STOP=0 never stops)")
