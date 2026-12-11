"""The journal of true calls (run/objective_calls.py): written in blocks, counted beside the journal."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run.objective_calls import IO_SHARE, SYNC_SECONDS, ObjectiveCalls, counted, counts_file, summarize  # noqa: E402


class Clock:
    """time.monotonic under the test's control; an fsync that takes `sync` seconds of it."""

    def __init__(self, sync=0.0):
        self.now, self.sync, self.syncs = 100.0, sync, 0

    def __call__(self):
        return self.now

    def fsync(self, _):
        self.now += self.sync
        self.syncs += 1

    def patches(self):
        return (patch("run.objective_calls.time.monotonic", side_effect=self),
                patch("run.objective_calls.os.fsync", side_effect=self.fsync))


class Backend:
    refused_value = -999.0

    def __init__(self, clock=None, seconds=0.0, look=None):
        self.clock, self.seconds, self.look = clock, seconds, look

    def evaluate_with_derived(self, x):
        if self.look is not None:
            self.look(x)
        if self.clock is not None:
            self.clock.now += self.seconds
        if x[0] < 0:
            raise RuntimeError("backend")
        return [-0.5 * float(np.sum(np.square(x))), 1.0]


def lines(journal):
    return journal.path.read_text().splitlines() if journal.path.exists() else []


class Blocks(unittest.TestCase):
    def run_with(self, clock, body, **options):
        with tempfile.TemporaryDirectory() as folder:
            first, second = clock.patches()
            with first, second:
                journal = ObjectiveCalls(folder, 0, **options)
                body(journal, Path(folder))
                if journal._stream is not None:
                    journal._stream.close()

    def test_an_instant_likelihood_is_written_when_its_share_is_done(self):
        clock = Clock()

        def body(journal, folder):
            backend = Backend()
            for v in range(50):
                journal.evaluate(backend, [v, 1.0])
            self.assertEqual(len(lines(journal)), 1)              # the first call's start: a block was due
            self.assertEqual(clock.syncs, 1)
            journal.write()                                        # the rank's share of the batch is done
            self.assertEqual(len(lines(journal)), 100)
            self.assertEqual(clock.syncs, 2)
            journal.write()                                        # nothing new: nothing written
            self.assertEqual((clock.syncs, journal.blocks), (2, 2))
            kept = json.loads(counts_file(journal.path).read_text())
            self.assertEqual(kept["bytes"], journal.path.stat().st_size)
            self.assertEqual(kept["stages"], {"initial/design": dict(attempts=50, finite=50)})

        self.run_with(clock, body)

    def test_a_slow_likelihood_has_every_call_on_disk_before_it_begins(self):
        clock, seen = Clock(), []

        def body(journal, folder):
            def look(x):                                           # inside the call: what is on disk now?
                last = json.loads(lines(journal)[-1])
                seen.append(last["event"] == "start" and last["x"] == [float(v) for v in x])

            backend = Backend(clock, seconds=2 * SYNC_SECONDS, look=look)
            for v in range(6):
                journal.evaluate(backend, [v, 1.0])
            self.assertEqual(seen, [True] * 6)
            self.assertEqual(clock.syncs, 6)

        self.run_with(clock, body)

    def test_a_slow_disk_costs_a_hundredth_of_the_time(self):
        clock = Clock(sync=2.5)                                    # a sync takes 2.5 s, a call 0.9 s

        def body(journal, folder):
            backend, start = Backend(clock, seconds=0.9), clock.now
            for v in range(2000):
                journal.evaluate(backend, [v, 1.0])
            spent = clock.now - start
            self.assertLess(spent, 2000 * 0.9 * (1 + IO_SHARE) + 2.5 + 1e-6)   # 1%, and the first block
            self.assertGreaterEqual(clock.syncs, 6)                # and still written every 250 s
            self.assertAlmostEqual(journal.seconds, 2.5 * clock.syncs)
            journal.write()
            self.assertEqual(len(lines(journal)), 4000)
            self.assertEqual(summarize(folder)["stages"]["initial/design"],
                             dict(attempts=2000, finite=2000, unfinished=0))

        self.run_with(clock, body)

    def test_an_exception_is_on_disk_before_it_is_raised(self):
        clock = Clock()

        def body(journal, folder):
            backend = Backend()
            journal.evaluate(backend, [1.0, 1.0])
            journal.stage = "audit/it0"
            with self.assertRaises(RuntimeError):
                journal.evaluate(backend, [-1.0, 1.0])
            events = [json.loads(line)["event"] for line in lines(journal)]
            self.assertEqual(events, ["start", "return", "start", "exception"])
            report = summarize(folder)["stages"]
            self.assertEqual(report["audit/it0"], dict(attempts=1, exceptions=1, unfinished=0))

        self.run_with(clock, body)

    def test_every_record_at_once_when_asked(self):
        clock = Clock()

        def body(journal, folder):
            backend = Backend()
            for v in range(50):
                journal.evaluate(backend, [v, 1.0])
            self.assertEqual(len(lines(journal)), 100)             # on disk, nothing held back
            self.assertEqual(clock.syncs, 1)                       # an instant likelihood: one sync a second
            for v in range(3):
                clock.now += 2 * SYNC_SECONDS                      # a slow one: before every call
                journal.evaluate(backend, [v, 1.0])
            self.assertEqual(clock.syncs, 4)
            self.assertFalse(counts_file(journal.path).exists())   # the counts come with a block
            journal.write()
            self.assertEqual(json.loads(counts_file(journal.path).read_text())["stages"]["initial/design"]["attempts"], 53)

        self.run_with(clock, body, every=True)


class Counts(unittest.TestCase):
    def journal(self, folder, n=5):
        journal = ObjectiveCalls(folder, 0)
        for v in range(n):
            journal.evaluate(Backend(), [v, 1.0])
        journal.write()
        journal._stream.close()
        return journal

    def test_the_summary_does_not_read_a_counted_journal(self):
        with tempfile.TemporaryDirectory() as folder:
            self.journal(folder)
            with patch("profiles.journal.records", side_effect=AssertionError("the journal was read")):
                report = summarize(folder)
            self.assertEqual(report["stages"]["initial/design"], dict(attempts=5, finite=5, unfinished=0))
            self.assertEqual(report["writing"]["journals"], 1)
            self.assertGreaterEqual(report["writing"]["blocks"], 1)

    def test_counts_that_do_not_hold_for_the_journal_are_not_used(self):
        with tempfile.TemporaryDirectory() as folder:
            journal = self.journal(folder)
            record = dict(event="start", id="x", stage="boost/it9", x=[0.0], time=0.0)
            with journal.path.open("a") as stream:                 # the journal grew after its counts were kept
                stream.write(json.dumps(record) + "\n")
            stages, wrote = counted(journal.path)
            self.assertEqual(stages["boost/it9"]["attempts"], 1)
            self.assertIsNone(wrote)
            self.assertEqual(summarize(folder)["stages"]["boost/it9"], dict(attempts=1, unfinished=1))
            counts_file(journal.path).write_text('{"bytes": 12, "stag')     # torn by a kill
            self.assertEqual(counted(journal.path)[0]["initial/design"]["attempts"], 5)

    def test_a_journal_from_before_is_read_once(self):
        with tempfile.TemporaryDirectory() as folder:
            journal = self.journal(folder)
            counts_file(journal.path).unlink()                      # as an earlier CLiENT left it
            self.assertEqual(summarize(folder)["stages"]["initial/design"]["attempts"], 5)
            with patch("profiles.journal.records", side_effect=AssertionError("read again")):
                self.assertEqual(summarize(folder)["stages"]["initial/design"]["attempts"], 5)

    def test_refused_and_nonfinite_are_counted_by_status(self):
        class Mixed:
            refused_value = -999.0

            def evaluate_with_derived(self, x):
                return [[0.0, -np.inf, -999.0][int(x[0])]]

        with tempfile.TemporaryDirectory() as folder:
            journal = ObjectiveCalls(folder, 0)
            for v in range(3):
                journal.evaluate(Mixed(), [v])
            journal.write()
            journal._stream.close()
            self.assertEqual(summarize(folder)["stages"]["initial/design"],
                             dict(attempts=3, finite=1, nonfinite=1, refused=1, unfinished=0))


class Setting(unittest.TestCase):
    def test_storage_call_journal(self):
        from config.config import StorageConfig

        self.assertEqual(StorageConfig.from_dict(None).call_journal, "blocks")
        self.assertEqual(StorageConfig.from_dict(dict(call_journal="every")).call_journal, "every")
        with self.assertRaisesRegex(ValueError, "storage.call_journal"):
            StorageConfig.from_dict(dict(call_journal="never"))


if __name__ == "__main__":
    unittest.main()
