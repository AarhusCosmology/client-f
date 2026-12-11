"""Stage-separated objective attempts, written in blocks; these are not internal solver counts."""
import atexit
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np
from run.storage import write_json


# The journal is the one thing a run writes per true evaluation, on every rank, so it is written rarely: a rank
# keeps its records in memory and writes them as one block (ObjectiveCalls.write) when its share of a batch is
# done and, before a call, when a block is due. A block is due SYNC_SECONDS after the last one, and not before
# the last one's own cost has shrunk to IO_SHARE of the time since: the journal never takes more than one part
# in a hundred of a rank's time, whatever the file system does.
#
# WHY (11 December 2026): until then every record was appended and flushed at once and the file synced before a
# call, at most once a second. On Grendel four ranks in 48 took 2 to 3 s longer per evaluation than the others
# in working hours; unnoticed with evaluations of 20 s, a factor of four with the 0.9 s of a nuisance-only
# evaluation, and a batch waits for its slowest rank (2461 s against 907 s). The journals were also the largest
# item of every run folder (3.7 kB per evaluation) and were read again in full after every acquisition for the
# counts; those are now kept beside each journal (counts_file).
#
# With evaluations longer than a block's wait -- a second on a healthy disk, a hundred times a block's cost on a
# slow one -- every call is still on disk before it begins, as it was. A shorter evaluation that kills its
# process takes the records since the last block with it, the fatal point among them: storage.call_journal:
# every writes each record at once, as before, for hunting such a likelihood.
SYNC_SECONDS = 1.0
IO_SHARE = 0.01
COUNTED = dict(start='attempts', exception='exceptions', truncated='uncertain_tail_records')
_OPEN = []                                       # this process's journals: summarize writes theirs first


def counts_file(path):
    """The counts of a journal's records by stage, beside it: {bytes, stages, blocks, seconds}. They hold for
    the journal as it was at `bytes` long, and are used only while it still is (counted)."""
    return Path(path).with_suffix('.counts.json')


def _count(counts, record):
    key = COUNTED.get(record['event']) or (record['status'] if record['event'] == 'return' else None)
    if key:
        counts[record['stage']][key] += 1


class ObjectiveCalls:
    def __init__(self, directory, rank, every=False):
        self.directory = Path(directory) / 'objective_calls'
        self.directory.mkdir(exist_ok=True)
        self.path = self.directory / f'rank{rank}-{uuid.uuid4().hex}.jsonl'
        self.stage = 'initial/design'
        self.every = bool(every)                 # storage.call_journal: every
        self.counts = defaultdict(Counter)       # of this process's records by stage, written or not yet
        self.seconds = 0.0                       # spent writing, and in how many blocks
        self.blocks = 0
        self._pending = []
        self._stream = None
        self._bytes = 0                          # of self.path, all written here
        self._counted = -1                       # the bytes the counts file holds for
        self._written = -float('inf')
        self._wait = SYNC_SECONDS
        self._synced = -SYNC_SECONDS
        _OPEN.append(self)
        atexit.register(self._at_exit)

    def append(self, record):
        """The record joins the block; the block is written before a call when it is due (see the top of
        this file). With storage.call_journal: every, each record is written and flushed at once and the
        file synced before a call at most every SYNC_SECONDS, as until 11 December 2026."""
        self._pending.append(json.dumps(record, allow_nan=False) + '\n')
        _count(self.counts, record)
        now = time.monotonic()
        if self.every:
            sync = record['event'] != 'return' and now - self._synced >= SYNC_SECONDS
            self._put(sync)
            if sync:
                self._synced = time.monotonic()    # after the sync: a slow one is not repeated at the next call
        elif record['event'] != 'return' and now - self._written >= self._wait:
            self.write()

    def _put(self, sync):
        if self._stream is None:
            self._stream = self.path.open('a')
        block = ''.join(self._pending)
        self._stream.write(block)
        self._stream.flush()
        if sync:
            os.fsync(self._stream.fileno())
        self._bytes += len(block.encode())
        self._pending.clear()

    def write(self):
        """Everything not yet written, as one block, synced, and the counts beside it. Called when a rank's
        share of a batch is done (client.py), before a call when a block is due, and after an exception."""
        if not self._pending and (self._stream is None or self._counted == self._bytes):
            return                               # nothing recorded yet, or all of it written and counted
        started = time.monotonic()
        self._put(sync=True)
        self.blocks += 1
        took = time.monotonic() - started
        # the counts file is small and may be torn by a kill: it is then not used (counted)
        counts_file(self.path).write_text(json.dumps(dict(
            bytes=self._bytes, stages={k: dict(v) for k, v in self.counts.items()},
            blocks=self.blocks, seconds=self.seconds + took)))
        self._counted = self._bytes
        self._written = time.monotonic()
        took = self._written - started
        self.seconds += took
        self._wait = max(SYNC_SECONDS, took / IO_SHARE)

    def _at_exit(self):
        try:
            self.write()
        except (OSError, ValueError):            # the run folder is gone, or the stream closed: nothing to keep
            pass

    def evaluate(self, likelihood, point):
        call = uuid.uuid4().hex
        self.append(dict(event='start', id=call, stage=self.stage,
                         x=np.asarray(point, float).tolist(), time=time.time()))
        try:
            values = np.asarray(likelihood.evaluate_with_derived(point), float)
            native = float(values.ravel()[0])
            status = ('refused' if native == getattr(likelihood, 'refused_value', None)
                      else 'finite' if np.isfinite(native) else 'nonfinite')
        except Exception as exc:
            self.append(dict(event='exception', id=call, stage=self.stage,
                             error=f'{type(exc).__name__}: {exc}'))
            self.write()                         # the failed call and its point are on disk before it is raised
            raise
        self.append(dict(event='return', id=call, stage=self.stage, status=status,
                         values=[float(v) if np.isfinite(v) else None for v in values.ravel()],
                         nonfinite=[str(v) if not np.isfinite(v) else None for v in values.ravel()]))
        return values


def counted(path):
    """({stage: counts}, writing) of one journal: from its counts file when that holds for the journal as long
    as it is now, else from the journal itself, read whole (one written before 11 December 2026, or by a
    process that was killed); the counts are then kept beside it for the next time. writing: (blocks, seconds)
    of the process that wrote it, or None."""
    from profiles.journal import records
    path = Path(path)
    size = path.stat().st_size
    try:
        kept = json.loads(counts_file(path).read_text())
        if kept['bytes'] == size:
            return ({stage: Counter(counts) for stage, counts in kept['stages'].items()},
                    (kept['blocks'], kept['seconds']) if kept.get('blocks') else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    stages = defaultdict(Counter)
    for record in records(path, quarantine=True):
        _count(stages, record)
    if path.stat().st_size == size:
        try:
            counts_file(path).write_text(json.dumps(dict(bytes=size, stages={k: dict(v) for k, v in stages.items()})))
        except OSError:
            pass
    return stages, None


def inherited_values(root):
    """(record, count, note) of what a branch took over from its source: the record
    hpc/analysis/branch_run.py writes (branch_provenance/imports.json). This runs after every
    acquisition, so a record that cannot be read is reported, not raised: the count is then
    not known (None), as it is for a branch made before the tool kept the source's journals
    apart, whose stages hold the source's calls too."""
    file = root / 'branch_provenance' / 'imports.json'
    if file.exists():
        try:
            record = json.loads(file.read_text())
            count = record['imports']
            if type(count) is not int or count < 0:
                raise ValueError(f'imports is {count!r}')
            return record, count, None
        except (OSError, ValueError, KeyError, TypeError) as error:
            return None, None, (f'branch_provenance/imports.json cannot be read ({type(error).__name__}: {error}): '
                                'the values inherited from the source are not counted here.')
    if (root / 'BRANCHED_FROM.txt').exists():
        return None, None, ('A branch made before its source\'s call journals were kept apart (no branch_provenance/): '
                            'the stages include the source\'s calls, those after the branch point too, and the '
                            'values inherited from the source are not counted.')
    return None, 0, None


def summarize(directory):
    root = Path(directory)
    for journal in _OPEN:                        # what this process still holds for this run is counted too
        if journal.directory == root / 'objective_calls':
            journal.write()
    totals = defaultdict(Counter)
    writing = []
    for path in (root / 'objective_calls').glob('rank*.jsonl'):
        stages, wrote = counted(path)
        for stage, counts in stages.items():
            totals[stage].update(counts)
        if wrote:
            writing.append(wrote)
    for count in totals.values():
        count['unfinished'] = count['attempts'] - sum(count[k] for k in ('finite', 'nonfinite', 'refused', 'exceptions'))
    inherited, imports, branch_note = inherited_values(root)
    report = dict(stages={k: dict(v) for k, v in sorted(totals.items())},
                  imports=imports, cache_hits=0,
                  inherited=inherited, note='Actual ordinary-pipeline objective attempts. '
                  'No internal C++ work count. Historical pre-journal calls are not reconstructed.')
    if writing:                                  # what the journals cost the ranks that wrote them in blocks
        seconds = [w[1] for w in writing]
        report['writing'] = dict(journals=len(writing), blocks=sum(w[0] for w in writing),
                                 seconds_all=sum(seconds), seconds_longest=max(seconds))
    if branch_note:
        report['branch_note'] = branch_note
    write_json(root / 'objective_calls' / 'summary.json', report)
    return report
