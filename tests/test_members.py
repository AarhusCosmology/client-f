"""training.members (training/members.py): the pieces rank 0 and the member ranks use, and one
member trained on a small analytic training set. The loop itself under MPI, with members on
other ranks, is tests/mpi_members_smoke.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import TrainingConfig  # noqa: E402
from run.storage import phase_outputs  # noqa: E402
from training import members  # noqa: E402

TRAINING = dict(learning_rate=1e-3, loss="msre", sigma_level=3, n_epochs=4, batch_size=32, validation_split=0.2,
                patience=10)


class Ranks(unittest.TestCase):
    def test_spread_and_never_rank_zero(self):
        self.assertEqual(members.member_ranks(96, 4), [24, 48, 72])
        self.assertEqual(members.member_ranks(4, 3), [1, 3])
        self.assertEqual(members.member_ranks(3, 3), [1, 2])
        for size in range(1, 20):
            for k in range(1, 8):
                ranks = members.member_ranks(size, k)
                self.assertEqual(len(ranks), min(k - 1, size - 1))
                self.assertEqual(len(set(ranks)), len(ranks))
                self.assertTrue(all(0 < r < size for r in ranks))

    def test_warning_when_the_members_cannot_train_at_once(self):
        # 12 members at 8 threads fit on two 48-core nodes; on one node they share the cores
        self.assertIsNone(members.oversubscription(96, 12, 8, 8, 48))
        self.assertIsNone(members.oversubscription(48, 6, 8, 8, 48))
        warning = members.oversubscription(48, 12, 8, 8, 48)
        self.assertIn("96 TensorFlow threads", warning)
        self.assertIn("2.0 times as long", warning)
        self.assertIn("At most 6 members train at once", warning)
        # one process: the members after rank 0's own network, one after another
        warning = members.oversubscription(1, 3, 4, 4, 8)
        self.assertIn("2 member(s) are trained on rank 0", warning)
        self.assertIn("about 3 times as long", warning)
        self.assertNotIn("TensorFlow threads (", warning)
        # fewer ranks than the node has cores: the node's cores count
        self.assertIsNone(members.oversubscription(3, 3, 2, 2, 8))
        self.assertIn("1.5 times as long", members.oversubscription(3, 3, 4, 4, 8))

    def test_no_member_ranks_on_one_process(self):
        self.assertEqual(members.member_ranks(1, 4), [])
        self.assertEqual(members.member_ranks(48, 1), [])

    def test_seeds_differ_and_are_fixed(self):
        seeds = {members.member_seed(42, it, k) for it in range(5) for k in range(4)}
        self.assertEqual(len(seeds), 20)
        self.assertEqual(members.member_seed(42, 3, 1), members.member_seed(42, 3, 1))
        self.assertIsInstance(members.member_seed(None, 0, 0), int)


class Selection(unittest.TestCase):
    def test_newest_rows(self):
        self.assertEqual(members.newest_rows(10, 7).tolist(), [False] * 7 + [True] * 3)
        self.assertTrue(members.newest_rows(5, 0).all())
        self.assertFalse(members.newest_rows(5, 9).any())

    def test_selection_is_a_share_of_the_newest_and_reproducible(self):
        newest = members.newest_rows(1000, 400)
        a = members.selection_rows(newest, 0.1, np.random.default_rng(1))
        b = members.selection_rows(newest, 0.1, np.random.default_rng(1))
        self.assertEqual(a.sum(), 60)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(a[:400].any())
        self.assertEqual(members.selection_rows(np.zeros(5, bool), 0.1, np.random.default_rng(0)).sum(), 0)
        self.assertEqual(members.selection_rows(members.newest_rows(5, 4), 0.1, np.random.default_rng(0)).sum(), 1)

    def test_previous_rows_counts_the_previous_set_and_its_audit(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "training_data").mkdir()
            (run / "audit").mkdir()
            (run / "training_data" / "data_it_2.csv").write_text("a,loglkl\n" + "1,2\n" * 30)
            (run / "audit" / "audit_it_2.csv").write_text("a,loglkl\n" + "1,2\n" * 4)
            self.assertEqual(members.previous_rows(run, 3), 34)
            self.assertEqual(members.previous_rows(run, 0), 0)
            self.assertEqual(members.previous_rows(run, 5), 0)


class Choice(unittest.TestCase):
    def result(self, member, loss, error=None):
        return dict(member=member, selection_loss=loss, error=error)

    def test_warm_kept_within_the_margin(self):
        kept, reason = members.choose([self.result(0, 1.0), self.result(1, 0.85), self.result(2, 0.9)], True, 0.2)
        self.assertEqual(kept, 0)
        self.assertIn("warm", reason)

    def test_cold_member_kept_when_clearly_better(self):
        kept, _ = members.choose([self.result(0, 1.0), self.result(1, 0.2), self.result(2, 0.7)], True, 0.2)
        self.assertEqual(kept, 1)

    def test_without_a_warm_network_the_lowest(self):
        kept, _ = members.choose([self.result(0, 1.0), self.result(1, 0.95), self.result(2, 0.9)], False, 0.2)
        self.assertEqual(kept, 2)

    def test_failed_members_never_kept(self):
        kept, _ = members.choose([self.result(0, 1.0), self.result(1, float("nan")),
                                  self.result(2, 0.1, error="MemoryError: x")], True, 0.2)
        self.assertEqual(kept, 0)
        kept, _ = members.choose([self.result(0, float("nan"), error="x"), self.result(1, 0.5)], True, 0.2)
        self.assertEqual(kept, 1)
        with self.assertRaises(RuntimeError):
            members.choose([self.result(0, float("nan"), error="x")], True, 0.2)


class Pilot(unittest.TestCase):
    """The choice by the members' own posterior points (training.member_pilot)."""

    def test_depth_is_the_msre_scale(self):
        from training.losses import _chi2_quantile_wilson_hilferty

        for sigma, ndim in ((3, 16), (3, 24), (2, 5)):
            self.assertAlmostEqual(members.msre_scale(sigma, ndim),
                                   0.5 * float(_chi2_quantile_wilson_hilferty(sigma, ndim)), places=4)
        self.assertAlmostEqual(members.msre_scale(3, 16), 19.2, places=1)

    def test_a_false_plateau_and_a_missed_peak_both_count(self):
        truth = np.array([-100.0, -100.0, -1.0, -2.0, np.nan])
        best, depth = 0.0, 10.0
        honest = np.array([-90.0, -110.0, -1.5, -2.5, 0.0])   # wrong far below, right near the best
        plateau = np.array([-3.0, -100.0, -1.0, -2.0, 0.0])    # puts a point 97 too high near the best
        missed = np.array([-100.0, -100.0, -30.0, -2.0, 0.0])  # the truth is near the best, it is not
        scores = members.pilot_scores(dict(a=honest, b=plateau, c=missed), truth, best, depth)
        self.assertAlmostEqual(scores["a"], 0.5)
        self.assertAlmostEqual(scores["b"], np.sqrt(97.0 ** 2 / 3))
        self.assertAlmostEqual(scores["c"], np.sqrt(29.0 ** 2 / 2))
        self.assertEqual(members.pilot_scores(dict(a=np.full(2, -40.0)), np.array([-50.0, -60.0]), 0.0, 10.0),
                         dict(a=float("inf")))
        refused = np.array([-1.0, -30000.0])                   # a launcher's fixed value: not a true value
        self.assertAlmostEqual(members.pilot_scores(dict(a=np.array([-2.0, -1.0])), refused, 0.0, 10.0,
                                                    ignore=-30000.0)["a"], 1.0)

    def test_the_corrected_score_removes_a_constant_offset_only(self):
        rng = np.random.default_rng(0)
        truth = -rng.uniform(0.0, 5.0, 400)
        best, depth = 0.0, 10.0
        offset = truth - 0.2 + 0.05 * rng.standard_normal(400)   # a constant offset, small scatter
        scatter = truth + 0.10 * rng.standard_normal(400)         # no offset, twice the scatter
        errors = members.pilot_errors(dict(a=offset, b=scatter), truth, best, depth)
        self.assertAlmostEqual(errors["a"]["offset"], -0.2, delta=0.01)
        self.assertLess(errors["a"]["offset_error"], 0.01)
        self.assertGreater(errors["a"]["rms"], errors["b"]["rms"])
        self.assertLess(errors["a"]["corrected"], errors["b"]["corrected"])
        self.assertAlmostEqual(errors["a"]["corrected"], 0.05, delta=0.01)
        for score, kept in (("rms", "b"), ("corrected", "a")):
            scores = members.pilot_scores(dict(a=offset, b=scatter), truth, best, depth, score=score)
            self.assertEqual(min(scores, key=scores.get), kept)
        with self.assertRaises(ValueError):
            members.pilot_scores(dict(a=offset), truth, best, depth, score="scatter")

    def test_the_corrected_score_still_sees_false_plateaus_and_missed_peaks(self):
        truth = np.array([-100.0, -100.0, -1.0, -2.0, -3.0, -1.5, -2.5, np.nan])
        best, depth = 0.0, 10.0
        plateau = np.array([-3.0, -100.0, -1.0, -2.0, -3.0, -1.5, -2.5, 0.0])     # 97 too high near the best
        missed = np.array([-100.0, -100.0, -30.0, -2.0, -3.0, -1.5, -2.5, 0.0])   # one of five near points missed
        errors = members.pilot_errors(dict(b=plateau, c=missed), truth, best, depth)
        self.assertEqual(errors["b"]["offset"], 0.0)                 # the median of the near points
        self.assertAlmostEqual(errors["b"]["corrected"], errors["b"]["rms"])
        self.assertEqual(errors["c"]["offset"], 0.0)                 # a minority of missed peaks is no offset
        self.assertAlmostEqual(errors["c"]["corrected"], np.sqrt(29.0 ** 2 / 5))
        # no pool point near the best: no offset is taken, so a plateau keeps its full error
        far = np.array([-50.0, -60.0])
        errors = members.pilot_errors(dict(a=np.array([-1.0, -1.0])), far, 0.0, 10.0)
        self.assertEqual(errors["a"]["offset"], 0.0)
        self.assertAlmostEqual(errors["a"]["corrected"], errors["a"]["rms"])

    def test_the_log_line_keeps_its_prefix_and_shows_the_offsets(self):
        errors = {0: dict(rms=0.21, offset=-0.19, offset_error=0.005, corrected=0.081),
                  1: dict(rms=0.116, offset=-0.01, offset_error=0.005, corrected=0.115)}
        scores = {k: v["corrected"] for k, v in errors.items()}
        line = members.pilot_line(scores, errors, {0: -0.18, 1: 0.0}, True, "corrected", "the warm network")
        self.assertTrue(line.startswith("Members' pilot errors: 0 (warm) 0.081 (offset -0.19, rms 0.21"), line)
        self.assertIn("without each member's offset", line)
        line = members.pilot_line({k: v["rms"] for k, v in errors.items()}, errors, {0: None, 1: None}, True, "rms",
                                  "member 1")
        self.assertEqual(line, "Members' pilot errors: 0 (warm) 0.21; 1 0.116. Kept: member 1")

    def test_the_setting(self):
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING)).member_pilot_score, "corrected")
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, member_pilot_score="rms")).member_pilot_score, "rms")
        with self.assertRaises(ValueError):
            TrainingConfig.from_dict(dict(TRAINING, member_pilot_score="scatter"))

    def test_a_run_scored_again_from_its_files(self):
        import pandas as pd

        sys.path.insert(0, str(ROOT / "hpc" / "analysis"))
        import member_pilot_scores

        rng = np.random.default_rng(1)
        truth = -rng.uniform(0.0, 5.0, 300)
        frame = pd.DataFrame(dict(loglkl=truth, member=np.repeat([0, 1, 2], 100),
                                  pred_member0=truth - 0.2 + 0.05 * rng.standard_normal(300),
                                  pred_member1=truth + 0.10 * rng.standard_normal(300),
                                  pred_member2=truth + 0.30 * rng.standard_normal(300)))
        record = dict(best=0.0, pilot_depth=10.0, warm=True, margin=0.2, kept=1, pilot_score="rms")
        result = member_pilot_scores.replay(record, frame)
        self.assertEqual(result["kept"], dict(corrected=0, rms=1))
        self.assertEqual(result["run_kept"], 1)
        text = "\n".join(member_pilot_scores.lines(21, result))
        self.assertIn("rms keeps 1, corrected keeps 0  <- differ", text)
        refused = frame.assign(loglkl=np.where(np.arange(300) < 10, -30000.0, truth))
        self.assertEqual(member_pilot_scores.replay(record, refused, refused=-30000.0)["kept"]["corrected"], 0)

    def test_choice_keeps_warm_within_the_margin(self):
        kept, reason = members.choose_by_pilot({0: 2.0, 1: 1.7, 2: 3.0}, True, 0.2)
        self.assertEqual(kept, 0)
        self.assertIn("warm", reason)
        kept, _ = members.choose_by_pilot({0: 12.5, 1: 2.1, 2: 1.8}, True, 0.2)
        self.assertEqual(kept, 2)
        kept, _ = members.choose_by_pilot({0: 2.0, 1: 1.9, 2: float("inf")}, False, 0.2)
        self.assertEqual(kept, 1)
        kept, _ = members.choose_by_pilot({0: float("inf"), 1: 4.0}, True, 0.2)
        self.assertEqual(kept, 1)
        kept, reason = members.choose_by_pilot({0: 4.0}, True, 0.2)
        self.assertEqual(kept, 0)
        with self.assertRaises(RuntimeError):
            members.choose_by_pilot({0: float("inf"), 1: float("nan")}, True, 0.2)

    def test_starts_without_a_region_are_the_best_distinct_points(self):
        x = np.array([[0, 0], [1, 1], [1, 1], [2, 2], [3, 3]], np.float32)
        y = np.array([1.0, 5.0, 5.0, 3.0, -1.0])
        starts = members.pilot_starts(None, x, y, 3, np.random.default_rng(0))
        self.assertEqual(starts.tolist(), [[1, 1], [2, 2], [0, 0]])

    def test_points_are_read_back_for_a_continued_run(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "trained_models/members").mkdir(parents=True)
            frame = pd.DataFrame(dict(a=[0.1, 0.2, 0.3], b=[1.0, 2.0, 3.0], member=[0, 1, 1],
                                      loglkl=[-3.0, -4.0, np.nan]))
            frame["derived:H0"] = [67.0, 68.0, 69.0]
            frame["pred_member0"] = [-3.1, -4.2, -5.0]
            frame.to_csv(run / "trained_models/members/pilot_it_4.csv", index=False)
            inputs, targets, derived = members.load_pilot(run, 4, ["a", "b"], ["H0", "sigma8"])
            self.assertEqual(inputs.tolist(), [[0.1, 1.0], [0.2, 2.0]])
            self.assertEqual(targets.tolist(), [-3.0, -4.0])
            self.assertEqual(derived[:, 0].tolist(), [67.0, 68.0])
            self.assertTrue(np.isnan(derived[:, 1]).all())
            with self.assertRaises(ValueError):
                members.load_pilot(run, 4, ["a", "c"])
            (run / "training_data").mkdir()
            (run / "training_data" / "data_it_4.csv").write_text("a,loglkl\n" + "1,2\n" * 10)
            self.assertEqual(members.previous_rows(run, 5), 12)


class BoostPhaseOnly(unittest.TestCase):
    def test_members_train_only_networks_trained_on_boost_points(self):
        # boosts from network 5: network 5 is the tempered phase's last, 6 the first trained on boost points
        self.assertEqual([n for n in range(10) if members.trains_members(12, 5, n)], [6, 7, 8, 9])
        self.assertFalse(any(members.trains_members(12, None, n) for n in range(10)))   # a run without boosts
        self.assertFalse(any(members.trains_members(1, 5, n) for n in range(10)))      # the default

    def test_a_run_without_boosts_is_refused(self):
        import yaml

        from config.config import Config

        raw = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
        raw["training"]["members"] = 3
        with self.assertRaises(ValueError):
            Config.from_dict(raw)
        raw["acquisition"]["boost"] = dict(n=24, start_iteration=1)
        self.assertEqual(Config.from_dict(raw).training.members, 3)


class Settings(unittest.TestCase):
    def test_the_device_setting(self):
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING)).member_device, "auto")
        for device in ("auto", "cpu", "gpu"):
            self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, member_device=device)).member_device, device)
        with self.assertRaises(ValueError):
            TrainingConfig.from_dict(dict(TRAINING, member_device="tpu"))

    def test_the_log_groups_members_by_device(self):
        line = members.devices_line([dict(member=0, device="GPU 0 (NVIDIA L40S)"), dict(member=1, device="GPU 0 (NVIDIA L40S)"),
                                     dict(member=2, device="GPU 0 (NVIDIA L40S)"), dict(member=3, device="CPU (8 threads)"),
                                     dict(member=5, device="GPU 0 (NVIDIA L40S)")])
        self.assertEqual(line, "   members trained on: 0-2, 5 GPU 0 (NVIDIA L40S); 3 CPU (8 threads)")

    def test_defaults_are_one_training(self):
        cfg = TrainingConfig.from_dict(dict(TRAINING))
        self.assertEqual((cfg.members, cfg.selection_share, cfg.member_margin, cfg.member_threads), (1, 0.1, 0.2, None))
        self.assertEqual((cfg.member_pilot, cfg.member_pilot_steps, cfg.member_pilot_walkers, cfg.member_pilot_depth),
                         (0, 20000, 256, None))

    def test_pilot_values_and_errors(self):
        cfg = TrainingConfig.from_dict(dict(TRAINING, members=6, member_pilot=100, member_pilot_steps=500,
                                            member_pilot_walkers=64, member_pilot_depth=25))
        self.assertEqual((cfg.member_pilot, cfg.member_pilot_steps, cfg.member_pilot_walkers, cfg.member_pilot_depth),
                         (100, 500, 64, 25.0))
        for bad in (dict(members=1, member_pilot=10), dict(members=3, member_pilot=-1),
                    dict(members=3, member_pilot=10, member_pilot_steps=2),
                    dict(members=3, member_pilot=10, member_pilot_walkers=1),
                    dict(members=3, member_pilot=10, member_pilot_depth=0)):
            with self.assertRaises(ValueError):
                TrainingConfig.from_dict(dict(TRAINING, **bad))

    def test_values_and_errors(self):
        cfg = TrainingConfig.from_dict(dict(TRAINING, members=4, selection_share=0.2, member_margin=0.0,
                                            member_threads=8))
        self.assertEqual((cfg.members, cfg.selection_share, cfg.member_margin, cfg.member_threads), (4, 0.2, 0.0, 8))
        for bad in (dict(members=0), dict(selection_share=0), dict(selection_share=1), dict(member_margin=1),
                    dict(member_threads=0)):
            with self.assertRaises(ValueError):
                TrainingConfig.from_dict(dict(TRAINING, **bad))


class RandomStartWeights(unittest.TestCase):
    """training.random_start_weights: which weights a boost-phase training from random weights keeps."""

    def test_the_rule(self):
        from training.training import keeps_last_weights

        self.assertTrue(keeps_last_weights(True, True))                   # warm, boost phase: always the last
        self.assertFalse(keeps_last_weights(True, False))                 # the ordinary loop: never
        self.assertTrue(keeps_last_weights(False, True))                  # random weights: last by default
        self.assertTrue(keeps_last_weights(False, True, "last"))
        self.assertFalse(keeps_last_weights(False, True, "best"))         # the epoch of the lowest validation loss
        self.assertFalse(keeps_last_weights(False, False, "last"))        # not in the ordinary loop
        self.assertFalse(keeps_last_weights(False, False))

    def test_the_setting(self):
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING)).random_start_weights, "last")
        self.assertEqual(TrainingConfig.__dataclass_fields__["random_start_weights"].default, "last")
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, random_start_weights="best")).random_start_weights,
                         "best")
        with self.assertRaises(ValueError):
            TrainingConfig.from_dict(dict(TRAINING, random_start_weights="first"))

    def test_a_member_keeps_its_last_weights_when_asked(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, size=(400, 3)).astype(np.float32)
        y = (-0.5 * 20 * (x ** 2).sum(1)).astype(np.float32).reshape(-1, 1)
        with tempfile.TemporaryDirectory() as d:
            task = dict(member=1, seed=7, threads=1, inputs=x, targets=y, selection_inputs=None,
                        selection_targets=None, background=None, restore_best=False,
                        model=dict(n_layers=2, n_neurons=16, activation="alsing"),
                        loss=dict(name="msre", sigma_level=3, chi2_dof=3, ess_floor=0.1),
                        schedule=dict(learning_rate=1e-3, n_epochs=4, batch_size=32, validation_split=0.2,
                                      patience=5, lr_schedule="none", lr_factor=0.3, lr_patience=75, lr_min=1e-6,
                                      lr_grace=100),
                        model_path=str(Path(d) / "m.keras"), history_path=str(Path(d) / "h.csv"))
            from unittest import mock

            import training.training as tt

            with mock.patch.object(tt, "train_model", wraps=tt.train_model) as trained:
                result = members.train_on_master(task)
            self.assertIsNone(result.get("error"), result.get("error"))
            self.assertIs(trained.call_args.kwargs["restore_best"], False)
            self.assertEqual((result["epochs"], result["epoch"]), (4, 4))   # the last of four epochs (from 1)


class PhaseFiles(unittest.TestCase):
    def test_training_phase_lists_the_members(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            for name in ("trained_models/members/model_it_3_member1.keras", "trained_models/members/members_it_3.json",
                         "training_history/history_it_3_member1.csv", "trained_models/members/model_it_13_member1.keras",
                         "training_history/history_it_13_member0.csv", "trained_models/members/pilot_it_3.csv",
                         "trained_models/members/pilot_it_13.csv"):
                (run / name).parent.mkdir(parents=True, exist_ok=True)
                (run / name).write_text("x")
            found = sorted(str(p.relative_to(run)) for p in phase_outputs(run, "training_it_3"))
            self.assertEqual(found, ["trained_models/members/members_it_3.json",
                                     "trained_models/members/model_it_3_member1.keras",
                                     "trained_models/members/pilot_it_3.csv",
                                     "training_history/history_it_3_member1.csv"])


class OneMember(unittest.TestCase):
    """A member trained from random weights on a small quadratic, as a member rank does."""

    def test_trains_saves_and_scores(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, size=(400, 3)).astype(np.float32)
        y = (-0.5 * 20 * (x ** 2).sum(1)).astype(np.float32).reshape(-1, 1)
        with tempfile.TemporaryDirectory() as d:
            task = dict(member=1, seed=7, threads=1, inputs=x[:360], targets=y[:360], selection_inputs=x[360:],
                        selection_targets=y[360:], background=None,
                        model=dict(n_layers=2, n_neurons=16, activation="alsing"),
                        loss=dict(name="msre", sigma_level=3, chi2_dof=3, ess_floor=0.1),
                        schedule=dict(learning_rate=1e-3, n_epochs=3, batch_size=32, validation_split=0.2,
                                      patience=5, lr_schedule="none", lr_factor=0.3, lr_patience=75, lr_min=1e-6,
                                      lr_grace=100),
                        model_path=str(Path(d) / "m.keras"), history_path=str(Path(d) / "h.csv"))
            result = members.train_on_master(task)
            self.assertIsNone(result.get("error"), result.get("error"))
            self.assertTrue(np.isfinite(result["selection_loss"]))
            self.assertTrue(Path(task["model_path"]).exists() and Path(task["history_path"]).exists())
            self.assertEqual(result["epochs"], 3)
            self.assertTrue(result["device"].startswith(("CPU", "GPU")), result["device"])   # where it trained
            json.dumps(result)                      # the summary record must be writable


class MemberChain(unittest.TestCase):
    """A member's chain for the pilot (sample_member), without a region and in a region of two
    ellipsoids (the mixture sampler of the boosts)."""

    @classmethod
    def setUpClass(cls):
        from likelihood.surrogate import ParameterInfo, SurrogateMetadata

        cls.directory = tempfile.TemporaryDirectory()
        d = Path(cls.directory.name)
        rng = np.random.default_rng(0)
        x = rng.uniform(-6, 6, size=(600, 2)).astype(np.float32)
        y = np.logaddexp(-0.5 * (((x - [-3, 0]) / 0.6) ** 2).sum(1), -0.5 * (((x - [3, 0]) / 0.6) ** 2).sum(1))
        cls.x, cls.y = x, y.astype(np.float32).reshape(-1, 1)
        task = dict(member=1, seed=3, threads=1, inputs=x[:540], targets=cls.y[:540], selection_inputs=x[540:],
                    selection_targets=cls.y[540:], background=None,
                    model=dict(n_layers=2, n_neurons=16, activation="alsing"),
                    loss=dict(name="msre", sigma_level=3, chi2_dof=2, ess_floor=0.1),
                    schedule=dict(learning_rate=3e-3, n_epochs=5, batch_size=32, validation_split=0.2, patience=5,
                                  lr_schedule="none", lr_factor=0.3, lr_patience=75, lr_min=1e-6, lr_grace=100),
                    model_path=str(d / "m.keras"), history_path=str(d / "h.csv"))
        result = members.train_on_master(task)
        assert result.get("error") is None, result
        SurrogateMetadata(tuple(ParameterInfo(name=n, label=n, scale=1.0, lower=-6.0, upper=6.0, center=0.0,
                                              sigma=1.0) for n in ("a", "b"))).save(d / "metadata.json")
        cls.task = dict(member=1, model_path=task["model_path"], metadata_path=str(d / "metadata.json"), n=40,
                        steps=200, walkers=16, seed=11)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_without_a_region(self):
        starts = members.pilot_starts(None, self.x, self.y, 16, np.random.default_rng(0))
        out = members.sample_on_master(dict(self.task, starts=starts, region_path=None))
        self.assertIsNone(out.get("error"), out.get("error"))
        self.assertEqual(out["points"].shape, (40, 2))
        self.assertTrue(np.all(np.abs(out["points"]) <= 6))

    def test_in_a_region_of_two_ellipsoids(self):
        from sampling.region import Region

        rng = np.random.default_rng(1)
        region = Region.from_clouds([rng.normal(m, 0.5, (300, 2)) for m in ([-3, 0], [3, 0])], [-6, -6], [6, 6],
                                    1.5, best=0.0)
        path = Path(self.directory.name) / "region.npz"
        region.save(path)
        state = np.random.get_state()
        out = members.sample_on_master(dict(self.task, starts=None, region_path=str(path)))
        self.assertIsNone(out.get("error"), out.get("error"))
        self.assertEqual(out["points"].shape, (40, 2))
        self.assertTrue(region.inside(out["points"]).all())
        self.assertTrue(np.array_equal(np.random.get_state()[1], state[1]))   # the run's own draws are untouched


if __name__ == "__main__":
    unittest.main()


class Combine(unittest.TestCase):
    """training.member_combine: weighted (docs/members.md, "Averaging the members")."""

    def test_weights_are_one_over_the_square_within_the_cut(self):
        w = members.combine_weights({0: 0.10, 1: 0.12, 2: 0.19, 3: 0.21, 4: np.nan}, within=2.0)
        self.assertEqual(sorted(w), [0, 1, 2])               # 0.21 > 2 x 0.10, NaN never weighted
        raw = {0: 1 / 0.10 ** 2, 1: 1 / 0.12 ** 2, 2: 1 / 0.19 ** 2}
        for k, v in w.items():
            self.assertAlmostEqual(v, raw[k] / sum(raw.values()))
        self.assertAlmostEqual(sum(w.values()), 1.0)

    def test_a_member_with_a_false_maximum_or_without_the_structure_gets_nothing(self):
        # the axion pilot: a false maximum scored 16 against 1.2-2.3; a comb found by one member
        self.assertNotIn(0, members.combine_weights({0: 16.1, 1: 2.26, 2: 2.0, 3: 2.3}, within=2.0))
        self.assertEqual(members.combine_weights({0: 0.0032, 1: 0.0099, 2: 0.0098}, within=2.0), {0: 1.0})

    def test_a_zero_score_and_no_score(self):
        self.assertEqual(members.combine_weights({0: 0.3, 1: 0.0, 2: 0.0}, within=2.0), {1: 1.0})
        with self.assertRaises(RuntimeError):
            members.combine_weights({0: np.nan}, within=2.0)

    @staticmethod
    def pool(n=1200, seed=11):
        """A pilot pool on a 3-parameter Gaussian: points, truth, best and depth."""
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 3))
        truth = -0.5 * (x ** 2).sum(1) - 40.0
        return rng, x, truth, float(truth.max()), 10.0

    def candidate(self, predictions, truth, best, depth, kept=0, within=2.0, margin=0.1):
        scores = members.pilot_scores(predictions, truth, best, depth, score="corrected")
        return members.combine_candidate(predictions, truth, best, depth, scores, kept, within, margin)

    def test_the_average_of_alike_members_is_used(self):
        # six members with independent errors of 0.1: the average's is 0.1 / sqrt(6) at the pool
        rng, x, truth, best, depth = self.pool()
        predictions = {k: truth + rng.normal(0, 0.1, len(truth)) for k in range(6)}
        record, average = self.candidate(predictions, truth, best, depth)
        self.assertTrue(record["used"], record)
        self.assertEqual(len(record["weights"]), 6)
        self.assertLess(record["pilot_error"], 0.6 * record["kept_pilot_error"])
        self.assertEqual(members.averaged(dict(kept=0, combine=record)), {k: record["weights"][str(k)] for k in range(6)})
        np.testing.assert_allclose(average, sum(record["weights"][str(k)] * predictions[k] for k in range(6)))
        # the same average at a margin it does not beat is not used
        record, _ = self.candidate(predictions, truth, best, depth, margin=0.9)
        self.assertFalse(record["used"])
        self.assertIsNone(members.averaged(dict(kept=0, combine=record)))

    def test_the_average_does_not_dilute_a_member_that_has_learnt_more(self):
        # the axion case: the kept member is right at a fifth of the pool (a structure the others
        # have half learnt) and the others are within the cut; the average is worse than the kept member
        rng, x, truth, best, depth = self.pool()
        region = x[:, 0] > 0.85
        predictions = {0: truth + rng.normal(0, 0.05, len(truth))}
        for k in range(1, 12):
            predictions[k] = truth + rng.normal(0, 0.05, len(truth)) - 0.4 * region
        record, average = self.candidate(predictions, truth, best, depth, within=1e6)
        self.assertEqual(len(record["weights"]), 12)
        self.assertFalse(record["used"], record)
        self.assertGreater(record["pilot_error"], record["kept_pilot_error"])
        self.assertIsNone(members.averaged(dict(kept=0, combine=record)))
        self.assertIn("not used", members.combine_line(record, 0))

    def test_one_member_within_the_cut_is_no_candidate(self):
        rng, x, truth, best, depth = self.pool()
        predictions = {0: truth + rng.normal(0, 0.01, len(truth)), 1: truth + rng.normal(0, 1.0, len(truth))}
        record, average = self.candidate(predictions, truth, best, depth)
        self.assertIsNone(average)
        self.assertFalse(record["used"])
        self.assertEqual(list(record["weights"]), ["0"])
        self.assertIn("Members not averaged: only member 0", members.combine_line(record, 0))

    def test_the_record_says_whether_the_network_is_an_average(self):
        self.assertIsNone(members.averaged(dict(kept=0)))
        self.assertIsNone(members.averaged(dict(kept=0, combine=dict(weights={"0": 1.0}, used=False))))
        self.assertIsNone(members.averaged(dict(kept=2, combine=dict(weights={"2": 0.6, "4": 0.4}, used=False))))
        self.assertEqual(members.averaged(dict(kept=2, combine=dict(weights={"2": 0.6, "4": 0.4}, used=True))),
                         {2: 0.6, 4: 0.4})

    def test_the_next_training_starts_from_the_kept_member(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "members").mkdir()
            self.assertEqual(members.warm_source(d, 7), d / "model_it_7.keras")           # no members
            (d / "members" / "members_it_7.json").write_text(json.dumps(dict(kept=3)))
            self.assertEqual(members.warm_source(d, 7), d / "model_it_7.keras")           # one kept
            combine = dict(method="weighted", weights={"3": 0.7, "5": 0.3}, used=False)
            (d / "members" / "members_it_7.json").write_text(json.dumps(dict(kept=3, combine=combine)))
            self.assertEqual(members.warm_source(d, 7), d / "model_it_7.keras")           # average not used
            (d / "members" / "members_it_7.json").write_text(json.dumps(dict(kept=3, combine=dict(combine, used=True))))
            self.assertEqual(members.warm_source(d, 7), d / "members" / "model_it_7_member3.keras")

    def test_the_loop_samples_the_kept_member_where_the_average_is_saved_only(self):
        sys.path.insert(0, str(ROOT / "hpc" / "analysis"))       # as tests/test_hpc_evidence.py
        from evidence_summary import loop_sampled_member

        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            models = run / "trained_models"
            (models / "members").mkdir(parents=True)
            record = models / "members" / "members_it_7.json"
            self.assertEqual(members.sampled_source(models, 7), models / "model_it_7.keras")     # no members
            self.assertIsNone(loop_sampled_member(run, 7))
            combine = dict(method="weighted", weights={"3": 0.7, "5": 0.3}, used=True, sampled="average")
            for change, member in ((dict(), None),                                   # the average is sampled
                                   (dict(sampled="kept", used=False), None),          # no average
                                   (dict(sampled="kept", weights={"3": 1.0}), None),  # one member
                                   (dict(sampled="kept"), 3)):
                record.write_text(json.dumps(dict(kept=3, combine=dict(combine, **change))))
                self.assertEqual(members.sampled_member(json.loads(record.read_text())), member, change)
                self.assertEqual(loop_sampled_member(run, 7), member, change)
                self.assertEqual(members.sampled_source(models, 7), models / "model_it_7.keras" if member is None
                                 else models / "members" / "model_it_7_member3.keras")
                # the next training starts from the kept member whichever network is sampled
                self.assertEqual(members.warm_source(models, 7), models / "model_it_7.keras"
                                 if members.averaged(json.loads(record.read_text())) is None
                                 else models / "members" / "model_it_7_member3.keras")
            self.assertIn("the loop samples the kept member",
                          members.combine_line(dict(combine, sampled="kept", within=2.0, reason="r"), 3))
            self.assertNotIn("the loop samples", members.combine_line(dict(combine, within=2.0, reason="r"), 3))

    def test_the_average_is_one_flat_network_that_saves_reloads_and_copies(self):
        import tensorflow as tf

        from model.network import build_model, copy_model_dtype, fit_background, load_model
        from run.storage import save_model
        from training.audit import _predict

        tf.keras.utils.set_random_seed(5)
        rng = np.random.default_rng(3)
        x = rng.normal(size=(400, 3)).astype("float32")
        y = -0.5 * (x ** 2).sum(1) - 40.0
        background = fit_background(x, y, depth=10.0)
        test = rng.normal(size=(200, 3)).astype("float32")
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for k in (0, 2, 5):
                net = build_model(x, y, 2, 12, "alsing", background=background)
                paths[k] = str(Path(d) / f"model_it_1_member{k}.keras")
                save_model(net, Path(paths[k]))
            weights = {0: 0.5, 2: 0.3, 5: 0.2}
            expected = sum(w * _predict(load_model(paths[k]), test) for k, w in weights.items())
            average = members.ensemble_model(paths, weights)
            self.assertFalse(any(isinstance(layer, tf.keras.Model) for layer in average.layers))   # flat
            save_model(average, Path(d) / "model_it_1.keras")
            loaded = load_model(Path(d) / "model_it_1.keras")
            np.testing.assert_allclose(_predict(loaded, test), expected, rtol=0, atol=1e-4)
            expected64 = sum(w * _predict(copy_model_dtype(load_model(paths[k]), "float64"), test)
                             for k, w in weights.items())
            # the weights are held at single precision: 1e-8 of the value, far below a network's own rounding
            np.testing.assert_allclose(_predict(copy_model_dtype(loaded, "float64"), test), expected64, rtol=0,
                                       atol=1e-5)

    def test_the_setting(self):
        import yaml

        from config.config import Config

        default = TrainingConfig.from_dict(dict(TRAINING))
        self.assertEqual((default.member_combine, default.member_combine_method), ("auto", "keep"))
        # auto (the default): the average is a candidate wherever the pilot runs, and never without it
        piloted = TrainingConfig.from_dict(dict(TRAINING, members=6, member_pilot=100))
        self.assertEqual((piloted.member_combine, piloted.member_combine_method), ("auto", "weighted"))
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, members=6)).member_combine_method, "keep")
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, members=6, member_pilot=100,
                                                       member_combine="keep")).member_combine_method, "keep")
        cfg = TrainingConfig.from_dict(dict(TRAINING, members=6, member_pilot=100, member_combine="weighted",
                                            member_combine_within=1.5))
        self.assertEqual((cfg.member_combine, cfg.member_combine_within, cfg.member_combine_margin),
                         ("weighted", 1.5, 0.1))
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, members=6, member_pilot=100, member_combine="weighted",
                                                       member_combine_margin=0.0)).member_combine_margin, 0.0)
        self.assertEqual(cfg.member_combine_sampled, "kept")                         # the default: cheap
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, members=6, member_pilot=100, member_combine="weighted",
                                                       member_combine_sampled="average")).member_combine_sampled, "average")
        for bad in (dict(members=6, member_pilot=100, member_combine="weighted", member_combine_sampled="both"),
                    dict(members=6, member_pilot=100, member_combine="mean"),
                    dict(members=6, member_combine="weighted"),                       # needs the pilot
                    dict(members=6, member_pilot=100, member_combine="weighted", member_combine_within=0.9),
                    dict(members=6, member_pilot=100, member_combine="weighted", member_combine_margin=-0.1),
                    dict(members=6, member_pilot=100, member_combine="weighted", member_combine_margin=1.0)):
            with self.assertRaises(ValueError):
                TrainingConfig.from_dict(dict(TRAINING, **bad))
        raw = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
        raw["acquisition"]["boost"] = dict(n=24, start_iteration=1)
        raw["training"].update(members=3, member_pilot=12, member_combine="weighted")
        self.assertEqual(Config.from_dict(raw).training.member_combine, "weighted")
        raw["acquisition"]["audit"] = {}
        self.assertIsNotNone(Config.from_dict(raw).acquisition.audit)                 # on the kept member
        raw["training"]["member_combine_sampled"] = "average"
        with self.assertRaises(ValueError):                                           # its fine-tunes
            Config.from_dict(raw)
        del raw["training"]["member_combine"]                                         # auto: weighted too
        with self.assertRaises(ValueError):
            Config.from_dict(raw)
        raw["training"]["member_combine"] = "keep"
        self.assertEqual(Config.from_dict(raw).training.member_combine_method, "keep")

    def test_a_network_the_audit_fine_tuned_is_its_kept_member(self):
        with tempfile.TemporaryDirectory() as d:
            models = Path(d)
            (models / "members").mkdir()
            record = models / "members" / "members_it_7.json"
            self.assertFalse(members.audit_replaced(models, 7))                                   # no members
            self.assertFalse(members.network_is_average(models, 7))
            record.write_text(json.dumps(dict(kept=3)))
            self.assertFalse(members.audit_replaced(models, 7))                                   # no average
            self.assertFalse(members.network_is_average(models, 7))
            combine = dict(method="weighted", weights={"3": 0.7, "5": 0.3}, used=True, sampled="kept", reason="r")
            record.write_text(json.dumps(dict(kept=3, combine=combine)))
            self.assertTrue(members.network_is_average(models, 7))
            self.assertEqual(members.sampled_source(models, 7), models / "members" / "model_it_7_member3.keras")
            self.assertTrue(members.audit_replaced(models, 7))
            self.assertFalse(members.network_is_average(models, 7))
            after = json.loads(record.read_text())
            self.assertEqual((after["combine"]["used"], after["combine"]["audit"]), (False, True))
            self.assertIn("the audit fine-tuned the kept member", after["combine"]["reason"])
            self.assertIsNone(members.averaged(after))
            # network 7 is the fine-tuned member, saved as model_it_7.keras: sampled and warm-started from there
            self.assertEqual(members.sampled_source(models, 7), models / "model_it_7.keras")
            self.assertEqual(members.warm_source(models, 7), models / "model_it_7.keras")
            self.assertFalse(members.audit_replaced(models, 7))                                   # once
