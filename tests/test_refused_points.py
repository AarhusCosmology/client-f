"""The launcher's handling of points the likelihood refuses (hpc/refused.py): the
CLIENT_REFUSED_VALUE settings, the value read off a design, and the wrapped likelihood."""

import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hpc"))

try:
    from cobaya.log import LoggedError
except ImportError:  # the wrapper is about Cobaya's own errors
    LoggedError = None

import refused  # noqa: E402
from likelihood.base import BaseLikelihood, ParameterInfo  # noqa: E402


def setting(text):
    with mock.patch.dict(os.environ, {} if text is None else {"CLIENT_REFUSED_VALUE": text}, clear=text is None):
        return refused.refused_setting()


class SettingTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(setting(None), ("auto", 0.05))      # unset: the switch, at a share of 5%
        self.assertEqual(setting("  "), ("auto", 0.05))
        self.assertEqual(setting("auto"), ("auto", 0.05))
        self.assertEqual(setting("auto:0.05"), ("auto", 0.05))
        self.assertEqual(setting("auto:0"), ("auto", 0.0))   # the first refused point of a batch switches
        self.assertEqual(setting("auto:1"), ("auto", 1.0))   # never: refused points are always dropped
        self.assertEqual(setting("-250000"), -250000.0)
        self.assertEqual(setting("design"), ("design", 0.5))
        self.assertEqual(setting("design:0.25"), ("design", 0.25))
        for bad in ("design:0", "design:1.5", "auto:1.5", "auto:-0.1", "auto:nan", "inf", "nan", "median"):
            with self.assertRaises(ValueError):
                setting(bad)
        for unset in (None, "design", "auto:0.2"):
            with mock.patch.dict(os.environ, {} if unset is None else {"CLIENT_REFUSED_VALUE": unset}, clear=unset is None):
                self.assertIsNone(refused.refused_value())  # not a number until a design or a switch has set it
        with mock.patch.dict(os.environ, {"CLIENT_REFUSED_VALUE": "-3e4"}):
            self.assertEqual(refused.refused_value(), -30000.0)

    def test_setting_text(self):
        # what a record keeps, and reads back as the same setting, to the last digit
        for text, written in ((None, "auto:0.05"), ("auto:0.25", "auto:0.25"), ("design", "design:0.5"),
                              ("-3e4", "-30000.0"), ("auto:0.123456789", "auto:0.123456789"),
                              ("-30000.123456789", "-30000.123456789")):
            self.assertEqual(refused.setting_text(setting(text)), written)
            self.assertEqual(setting(written), setting(text))

    def test_the_step_of_a_batch(self):
        # Rank 0's step for one batch (launch.py): (what happened, record); `values` changed in place.
        auto, pending = ("auto", 0.05), dict(setting="auto:0.05", threshold=0.05, value=-16.9)
        design = np.array([[-5.0, 1.0], [-np.inf, np.nan], [-30.0, 2.0], [-np.inf, np.nan]])   # with a derived column
        values = design.copy()
        what, record = refused.automatic_step(auto, None, None, True, "initial/design", values)
        self.assertEqual((what, record["value"], record["design_refused"]),
                         ("pending", refused.design_value([-5.0, -30.0])[0], 2))
        np.testing.assert_array_equal(values, design)                    # the design's refused points stay -inf
        batch = np.array([[-1.0, 0.5], [-np.inf, np.nan], [-2.0, 0.4]])
        what, record = refused.automatic_step(auto, None, pending, False, "acquisition/it0", batch)
        self.assertEqual((what, record["switched"]["refused"]), ("switch", 1))
        np.testing.assert_array_equal(batch[:, 0], [-1.0, -16.9, -2.0])  # the value, in the first column only
        self.assertTrue(np.isnan(batch[1, 1]))
        flat = np.array([-1.0, -np.inf])                                 # a likelihood without derived values
        self.assertEqual(refused.automatic_step(auto, None, pending, False, "boost/it3", flat)[0], "switch")
        np.testing.assert_array_equal(flat, [-1.0, -16.9])
        # nothing to do: another setting, a value already set, an empty batch, a stage that does not decide,
        # a new run's batch before its design, no pending value
        for arguments in ((-30000.0, -30000.0, None, False, "acquisition/it0"),
                          (("design", 0.5), -214.0, None, False, "acquisition/it0"),
                          (("design", 0.5), None, None, True, "initial/design"),
                          (auto, -16.9, pending, False, "acquisition/it1"),
                          (auto, None, pending, False, "acquisition/it0/injection"),
                          (auto, None, None, True, "audit/it0"),
                          (auto, None, None, False, "acquisition/it0")):
            batch = np.array([-1.0, -np.inf])
            self.assertEqual(refused.automatic_step(*arguments, batch), (None, None), arguments)
            np.testing.assert_array_equal(batch, [-1.0, -np.inf])
        for empty in (np.empty(0), np.empty((0, 3))):                    # the selector can choose no point
            self.assertEqual(refused.automatic_step(auto, None, pending, False, "acquisition/it0", empty), (None, None))
            self.assertEqual(refused.automatic_step(auto, None, None, True, "initial/design", empty), ("pending", None))

    def test_an_audit_decides_only_when_asked_and_when_it_is_complete(self):
        # CLIENT_REFUSED_AUDIT=1: the calls of one network's audit are counted together, and the first batch after
        # it switches the value on when more than the threshold of them were refused.
        for text, expected in ((None, False), ("0", False), ("1", True), ("true", True)):
            with mock.patch.dict(os.environ, {} if text is None else {"CLIENT_REFUSED_AUDIT": text}):
                os.environ.pop("CLIENT_REFUSED_AUDIT", None) if text is None else None
                self.assertEqual(refused.audit_decides(), expected, text)
        with mock.patch.dict(os.environ, {"CLIENT_REFUSED_AUDIT": "audit"}), self.assertRaises(ValueError):
            refused.audit_decides()
        auto, pending = ("auto", 0.05), dict(setting="auto:0.05", threshold=0.05, value=-16.9)
        tally = {}
        refused.audit_tally(tally, "audit/it4", np.array([[-1.0, 0.5], [-np.inf, np.nan], [-2.0, 0.4]]))   # with a derived column
        refused.audit_tally(tally, "audit/it4", np.array([-3.0] * 17))
        refused.audit_tally(tally, "acquisition/it4", np.array([-np.inf] * 5))      # not an audit's: not counted
        refused.audit_tally(tally, "audit/it4", np.empty(0))
        self.assertEqual(tally, {"audit/it4": [20, 1]})
        self.assertIsNone(refused.audit_switch(tally, "acquisition/it4", pending))  # 1 of 20 is not more than 0.05
        refused.audit_tally(tally, "audit/it4", np.array([-np.inf, -4.0]))
        record = refused.audit_switch(tally, "acquisition/it4", pending)
        self.assertEqual(record["switched"], dict(stage="audit/it4", points=22, refused=2, share=2 / 22,
                                                  applied_at="acquisition/it4"))
        self.assertEqual(refused.switched_iteration(record), 4)
        self.assertIsNone(refused.audit_switch(tally, "audit/it4", pending))        # that audit is not complete
        self.assertIsNone(refused.audit_switch(tally, "acquisition/it4", None))     # no value waiting
        self.assertIsNone(refused.audit_switch({}, "acquisition/it4", pending))
        # the step of the batch after the audit: its own refused points are the first to carry the value
        batch = np.array([-1.0, -np.inf, -2.0] + [-3.0] * 97)                       # 1% refused: it does not decide itself
        self.assertEqual(refused.automatic_step(auto, None, pending, False, "acquisition/it4", batch.copy()), (None, None))
        what, record = refused.automatic_step(auto, None, pending, False, "acquisition/it4", batch, audits=tally)
        self.assertEqual((what, record["switched"]["stage"], batch[1]), ("switch", "audit/it4", -16.9))
        # the batch's own share decides first, and a value already set or another setting is left alone
        full = np.array([-1.0, -np.inf])
        self.assertEqual(refused.automatic_step(auto, None, pending, False, "boost/it9", full, audits=tally)[1]["switched"]["stage"],
                         "boost/it9")
        for arguments in ((auto, -16.9, pending, False, "acquisition/it4"), (("design", 0.5), None, None, False, "acquisition/it4")):
            self.assertEqual(refused.automatic_step(*arguments, np.array([-1.0, -np.inf]), audits=tally), (None, None))
        # of several finished audits the latest above the threshold decides
        several = {"audit/it3": [10, 5], "audit/it10": [10, 2], "audit/it11": [10, 0]}
        self.assertEqual(refused.audit_switch(several, "boost/it11", pending)["switched"]["stage"], "audit/it10")

    def test_a_switch_holds_while_its_batch_is_in_the_run(self):
        # The batch that switched the value on is in the training set of the next network. A recovery
        # (an acquisition not committed) or a rewind sets that set aside, and the run waits again.
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "training_data").mkdir()
            switched = dict(value=-16.9, switched=dict(stage="acquisition/it2"))
            self.assertFalse(refused.switch_held(switched, run))
            for name in ("data_it_3.csv", "added_it_3.csv"):           # whole, or as the rows it added
                (run / "training_data" / name).write_text("x,loglkl\n")
                self.assertTrue(refused.switch_held(switched, run))
                (run / "training_data" / name).unlink()
            (run / "training_data" / "added_it_5.csv").write_text("x,loglkl\n")
            self.assertTrue(refused.switch_held(dict(switched, switched=dict(stage="boost/it4")), run))
            self.assertTrue(refused.switch_held(dict(value=-214.0, setting="design"), run))   # set from the start

    def test_value_from_a_design(self):
        # The quantile of the finite values, rounded down to three significant digits: the two
        # boxes of the first real use had medians -238 197.7 and -30 648.07.
        self.assertEqual(refused.design_value([-30648.07, -20000.0, -113462.2, -np.inf, np.nan]), (-30700.0, -30648.07))
        self.assertEqual(refused.design_value([-238197.7] * 3)[0], -239000.0)
        self.assertEqual(refused.design_value([1234.5, 10.0, 5000.0])[0], 1230.0)  # down, also above zero
        values = np.linspace(-1000.0, 0.0, 101)
        self.assertEqual(refused.design_value(values, 0.25)[1], -750.0)
        self.assertLess(refused.design_value(values, 0.25)[0], refused.design_value(values, 0.5)[0])
        # never equal to a value the likelihood really gave: refused points are counted by it
        value, raw = refused.design_value([-30700.0, -1.0, -50000.0])
        self.assertEqual((value, raw), (-30800.0, -30700.0))
        with self.assertRaises(ValueError):
            refused.design_value([-np.inf, np.nan])

    def test_pending_record_from_a_design(self):
        # CLIENT_REFUSED_VALUE=auto: the value is read off the design as with `design` (its median),
        # but kept back; the design's own refused points stay -inf.
        design = [-30648.07, -20000.0, -113462.2, -np.inf, -np.inf, np.nan]
        record = refused.pending_record(design, ("auto", 0.01))
        self.assertEqual(record, dict(setting="auto:0.01", threshold=0.01, value=-30700.0, quantile=0.5,
                                      quantile_value=-30648.07, design_points=6, design_refused=3,
                                      design_best=-20000.0, design_worst=-113462.2))
        self.assertIsNone(refused.pending_record([-np.inf, np.nan], ("auto", 0.01)))   # nothing to read it off

    def test_a_batch_the_network_chose_switches_above_the_threshold(self):
        pending = dict(setting="auto:0.01", threshold=0.01, value=-30700.0)
        batch = np.r_[np.full(98, -10.0), -np.inf, -np.inf]           # 2% refused
        record = refused.switch(batch, "acquisition/it0", pending)
        self.assertEqual(record, dict(pending, switched=dict(stage="acquisition/it0", points=100, refused=2, share=0.02)))
        self.assertEqual(refused.switch(batch, "boost/it12", pending)["switched"]["stage"], "boost/it12")
        self.assertEqual(refused.switch(np.r_[np.full(99, -10.0), np.nan], "acquisition/it3",
                                        dict(pending, threshold=0.0))["switched"]["refused"], 1)   # a NaN is refused too
        # not above the threshold: 1 of 100 is 1%, which is not more than 1%
        self.assertIsNone(refused.switch(np.r_[np.full(99, -10.0), -np.inf], "acquisition/it0", pending))
        self.assertIsNone(refused.switch(np.full(100, -10.0), "acquisition/it0", dict(pending, threshold=0.0)))
        self.assertIsNone(refused.switch(np.full(100, -np.inf), "acquisition/it0", dict(pending, threshold=1.0)))
        self.assertIsNone(refused.switch(np.array([]), "acquisition/it0", pending))
        # Only the points the network chose: the design spans the box, an injection's Gaussian and the
        # audit's climbs reach refused regions in runs that are fine (80-100% of the calendar's injections).
        for stage in ("initial/design", "initial/design/injection", "acquisition/it0/injection", "audit/it2",
                      "members/it4", "", None):
            self.assertIsNone(refused.switch(batch, stage, pending))
        self.assertIsNone(refused.switch(batch, "acquisition/it0", None))   # nothing pending: no switch

    def test_a_continued_run_keeps_what_it_was_started_with(self):
        auto, pending = ("auto", 0.01), dict(setting="auto:0.01", threshold=0.01, value=-30700.0)
        switched = dict(pending, switched=dict(stage="acquisition/it0"))
        # switched, or a run with a value of any setting: the run's value, for the automatic and the design settings
        self.assertEqual(refused.continued(auto, switched, pending), (-30700.0, None))
        self.assertEqual(refused.continued(("design", 0.5), dict(value=-214.0, setting="design:0.5"), None), (-214.0, None))
        self.assertEqual(refused.continued(auto, dict(value=-214.0, setting="design:0.5"), None), (-214.0, None))
        self.assertEqual(refused.continued(-214.0, dict(value=-214.0), None), (-214.0, None))
        with self.assertRaises(RuntimeError):
            refused.continued(-650.0, dict(value=-214.0), None)
        # automatic, not switched yet: it goes on waiting, with the same threshold only
        self.assertEqual(refused.continued(auto, None, pending), (None, pending))
        for other in (("auto", 0.05), ("design", 0.5), -30700.0):
            with self.assertRaisesRegex(RuntimeError, "auto:0.01"):
                refused.continued(other, None, pending)
        # neither file: a run started before them, its refused points dropped; a number is taken as given
        self.assertEqual(refused.continued(auto, None, None), (None, None))
        self.assertEqual(refused.continued(-650.0, None, None), (None, None))
        with self.assertRaises(RuntimeError):
            refused.continued(("design", 0.5), None, None)

    def test_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "refused_value.json"
            self.assertIsNone(refused.read_record(path))
            refused.write_record(path, dict(value=-30700.0, setting="design"))
            self.assertEqual(refused.read_record(path), dict(value=-30700.0, setting="design"))
            self.assertEqual([p.name for p in Path(d).iterdir()], ["refused_value.json"])  # no temporary file left
            path.write_text("{")  # another rank still writing: not an error, just not there yet
            self.assertIsNone(refused.read_record(path))


class Fake(BaseLikelihood):
    """Finite below x0 = 0.6, a plain -inf (as a Boltzmann code's refusal) up to 0.8, and one of
    Cobaya's logged errors, which stop_at_error: false does not catch, above."""

    def _extract_params(self):
        return [ParameterInfo(name=f"p{i}", label=f"p{i}", scale=1.0, lower=0.0, upper=1.0, center=0.5, sigma=0.1)
                for i in range(2)]

    def _extract_derived(self):
        return [ParameterInfo(name="d0", label="d0")]

    def loglkl(self, x):
        return self.loglkl_and_derived(x)[0]

    def loglkl_and_derived(self, x):
        if x[0] > 0.8:
            raise LoggedError(QUIET, "Not possible to extrapolate to k=%g 1/Mpc", 3000 + 1000 * x[0])
        if x[0] > 0.6:
            return -np.inf, np.full(1, np.nan)
        if x[0] > 0.55:                 # a theory code's spectra not finite: Cobaya passes NaN on
            return np.nan, np.full(1, np.nan)
        return -float(np.sum((np.asarray(x) - 0.3) ** 2)), np.array([2.0 * x[0]])


FINITE, MINUS_INF, ERROR, NAN = [0.3, 0.3], [0.7, 0.3], [0.9, 0.3], [0.58, 0.3]
QUIET = logging.getLogger("refused-points-test")  # a logged error writes itself to its logger
QUIET.setLevel(logging.CRITICAL + 1)


@unittest.skipIf(LoggedError is None, "Cobaya is not installed")
class WrapperTests(unittest.TestCase):
    def wrapped(self, text, **arguments):
        with mock.patch.dict(os.environ, {} if text is None else {"CLIENT_REFUSED_VALUE": text}, clear=text is None):
            with mock.patch("builtins.print"):  # the first error of each kind is reported
                return refused.refuse_logged_errors(Fake(), **arguments)

    def values(self, truth):
        with mock.patch("builtins.print"):
            return [truth.loglkl(x) for x in (FINITE, MINUS_INF, ERROR)]

    def test_unset_a_refused_point_is_minus_infinity(self):
        truth = self.wrapped(None)
        self.assertEqual(self.values(truth), [0.0, -np.inf, -np.inf])  # the logged error no longer raises
        with mock.patch("builtins.print"):
            value, derived = truth.loglkl_and_derived(ERROR)
        self.assertTrue(np.isneginf(value) and np.isnan(derived).all() and derived.shape == (1,))
        self.assertEqual(sum(truth.refused_kinds.values()), 2)
        self.assertEqual((truth.refused_setting, truth.refused_value), (("auto", 0.05), None))

    def test_auto_waits_for_a_switch(self):
        # As `design`: -inf until rank 0 writes the value, then every rank takes it at its next refused point.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "refused_value.json"
            truth = self.wrapped(None, value_file=path)
            self.assertEqual(self.values(truth), [0.0, -np.inf, -np.inf])
            refused.write_record(path, dict(value=-214.0, setting="auto:0.01"))
            self.assertEqual(self.values(truth), [0.0, -214.0, -214.0])

    def test_a_nan_is_a_refused_point(self):
        # unset: -inf (left out of training, weight zero in a boost or a true check), counted once
        truth = self.wrapped(None)
        with mock.patch("builtins.print") as printed:
            self.assertTrue(np.isneginf(truth.loglkl(NAN)))
            value, derived = truth.loglkl_and_derived(NAN)
        self.assertTrue(np.isneginf(value) and np.isnan(derived).all())
        self.assertEqual(truth.refused_kinds["NaN"], 2)
        self.assertEqual(printed.call_count, 1)                          # the first one is reported
        self.assertEqual(truth.loglkl(FINITE), 0.0)                      # a real point is untouched
        # a value, and design before its value is set, as for any other refused point
        with mock.patch("builtins.print"):
            self.assertEqual(self.wrapped("-650").loglkl(NAN), -650.0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "refused_value.json"
            truth = self.wrapped("design", value_file=path)
            with mock.patch("builtins.print"):
                self.assertTrue(np.isneginf(truth.loglkl(NAN)))
                refused.write_record(path, dict(value=-214.0))
                self.assertEqual(truth.loglkl(NAN), -214.0)

    def test_a_number_replaces_every_refused_value(self):
        truth = self.wrapped("-650")
        self.assertEqual(self.values(truth), [0.0, -650.0, -650.0])
        with mock.patch("builtins.print"):
            self.assertEqual(truth.loglkl_and_derived(MINUS_INF)[0], -650.0)
            np.testing.assert_array_equal(truth.loglkl_and_derived(FINITE)[1], [0.6])  # a real point is untouched
        self.assertEqual(truth.refused_value, -650.0)

    def test_design_waits_for_the_value(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "refused_value.json"
            truth = self.wrapped("design", value_file=path)
            self.assertEqual((truth.refused_setting, truth.refused_value), (("design", 0.5), None))
            self.assertEqual(self.values(truth), [0.0, -np.inf, -np.inf])  # the design itself: nothing set yet
            refused.write_record(path, dict(value=-214.0))               # rank 0, after the design
            self.assertEqual(self.values(truth), [0.0, -214.0, -214.0])   # any rank, at its next refused point
            self.assertEqual(truth.refused_value, -214.0)
            path.unlink()
            self.assertEqual(self.values(truth), [0.0, -214.0, -214.0])   # read once, then kept
        # rank 0 sets its own copy directly, and a continued run sets it at start-up
        truth = self.wrapped("design")
        truth.set_refused_value(-30700)
        self.assertEqual(self.values(truth), [0.0, -30700.0, -30700.0])


if __name__ == "__main__":
    unittest.main()
