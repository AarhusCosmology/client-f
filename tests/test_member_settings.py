"""training.member_settings, training.member_epochs_limit and training.weight_decay (docs/members.md,
"Members with different settings"): the plateau rule with a hold against Keras's own callback, the
staircase's length, the decay of the Dense kernels only, the settings' validation, how they are
cycled over the members and turned into a member's schedule, the two rows of an input scale, and
members trained with settings of their own as a member rank trains them. The loop under MPI is
tests/mpi_members_smoke.py (case 15)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import TrainingConfig  # noqa: E402
from training import members  # noqa: E402
from training.training import (LowerOnPlateauAfterHold, PlateauRule, StopAfterScheduleExhausted,  # noqa: E402
                               build_callbacks, build_optimizer, schedule_epochs)

TRAINING = dict(learning_rate=1e-4, loss="msre", sigma_level=3, n_epochs=5000, batch_size=128,
                validation_split=0.1, patience=250, lr_schedule="plateau", lr_factor=0.3, lr_patience=75,
                lr_min=1e-6, lr_grace=100, members=6, member_pilot=100)
PROPOSAL = [{}, {"lr_hold": 226, "lr_patience": 25}, {"lr_hold": 226, "lr_patience": 25, "input_scale": "prior"},
            {"input_scale": "all"}]


def keras_lowerings(values, patience):
    """The epochs (1-based) at whose end Keras's ReduceLROnPlateau lowers the rate on `values`."""
    model = tf.keras.Sequential([tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-2), loss="mse")
    callback = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.9, patience=patience,
                                                    min_lr=0.0, verbose=0)      # never reaches its floor here
    callback.set_model(model)
    out, lr = [], 1e-2
    for epoch, value in enumerate(values):
        callback.on_epoch_end(epoch, {"val_loss": float(value)})
        new = float(tf.keras.backend.get_value(model.optimizer.learning_rate))
        if new < lr * 0.999:
            out.append(epoch + 1)
        lr = new
    return out


def rule_lowerings(values, patience, hold):
    rule = PlateauRule(patience, hold)
    return [epoch for epoch, value in enumerate(values, start=1) if rule.step(float(value))]


class HoldRule(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        # a falling loss (improvements of more than 1e-4), a plateau, a small fall, another plateau
        self.values = np.concatenate([np.linspace(1.0, 0.5, 12), 0.5 + 1e-5 * rng.standard_normal(40),
                                      np.linspace(0.5, 0.49, 3), 0.49 + 1e-5 * rng.standard_normal(40)])

    def test_without_a_hold_it_is_keras_rule(self):
        for patience in (1, 3, 7):
            self.assertEqual(rule_lowerings(self.values, patience, 0), keras_lowerings(self.values, patience))
            self.assertEqual(rule_lowerings(self.values, patience, patience), keras_lowerings(self.values, patience))

    def test_a_hold_delays_the_first_lowering_to_its_end(self):
        flat = np.full(60, 1e-5)                     # below Keras's absolute threshold: no improvement at all
        self.assertEqual(rule_lowerings(flat, 5, 0), [6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56])
        self.assertEqual(rule_lowerings(flat, 5, 20), [20, 25, 30, 35, 40, 45, 50, 55, 60])

    def test_a_fall_under_way_at_the_end_of_the_hold_keeps_the_rate(self):
        values = np.concatenate([np.full(15, 1.0), np.linspace(1.0, 0.9, 10), np.full(20, 0.9)])
        lowerings = rule_lowerings(values, 5, 18)
        self.assertGreater(lowerings[0], 25)         # no lowering while the loss falls after the hold

    def test_a_negative_or_fractional_hold_is_refused(self):
        for hold in (-1, 2.5):
            with self.assertRaises(ValueError):
                PlateauRule(5, hold)

    def test_build_callbacks_uses_the_held_rule_only_with_a_hold(self):
        kinds = [type(c).__name__ for c in build_callbacks("plateau", 0.3, 5, 1e-6, 10, 250)]
        self.assertEqual(kinds, ["ReduceLROnPlateau", "StopAfterScheduleExhausted"])
        kinds = [type(c).__name__ for c in build_callbacks("plateau", 0.3, 5, 1e-6, 10, 250, lr_hold=30)]
        self.assertEqual(kinds, ["LowerOnPlateauAfterHold", "StopAfterScheduleExhausted"])

    def test_schedule_epochs(self):
        self.assertEqual(schedule_epochs(1e-4, 0.3, 75, 1e-6, 100), 401)          # CLiENT's runs
        self.assertEqual(schedule_epochs(1e-4, 0.3, 25, 1e-6, 100, lr_hold=226), 401)   # the shortened hold
        self.assertEqual(schedule_epochs(1e-4, 0.3, 75, 1e-6, 100, lr_hold=300), 625)   # hold300 of the replays
        self.assertEqual(schedule_epochs(1e-6, 0.3, 75, 1e-6, 100), 101)          # starts at lr_min

    def test_a_real_fit_runs_the_staircase_of_schedule_epochs(self):
        class ConstantValLoss(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs["val_loss"] = 1.0              # never improves: the staircase

        rng = np.random.default_rng(0)
        x = rng.standard_normal((64, 2)).astype(np.float32)
        y = rng.standard_normal(64).astype(np.float32)
        model = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-2), loss="mse")
        callbacks = [ConstantValLoss()] + build_callbacks("plateau", 0.3, 5, 1e-4, 10, 250, lr_hold=20)
        history = model.fit(x, y, epochs=500, batch_size=32, validation_split=0.25, verbose=0, callbacks=callbacks)
        lr = np.array(history.history["learning_rate"])
        self.assertEqual(len(lr), schedule_epochs(1e-2, 0.3, 5, 1e-4, 10, lr_hold=20))
        self.assertTrue(np.allclose(lr[:20], 1e-2, rtol=1e-6, atol=0.0))   # held for the first 20 epochs
        self.assertLess(lr[20], 1e-2)


class WeightDecay(unittest.TestCase):
    def test_zero_is_adam(self):
        self.assertIsInstance(build_optimizer(1e-3), tf.keras.optimizers.Adam)
        self.assertNotIsInstance(build_optimizer(1e-3), tf.keras.optimizers.AdamW)
        self.assertIsInstance(build_optimizer(1e-3, 0.0), tf.keras.optimizers.Adam)

    def test_only_the_dense_kernels_are_decayed(self):
        from model.network import build_model

        rng = np.random.default_rng(1)
        x = rng.uniform(-1, 1, (50, 3)).astype(np.float32)
        model = build_model(x, -(x ** 2).sum(1), n_layers=2, n_neurons=8, activation="alsing")
        optimizer = build_optimizer(1e-2, 0.5)
        optimizer.build(model.trainable_variables)
        before = [v.numpy().copy() for v in model.trainable_variables]
        optimizer.apply_gradients([(tf.zeros_like(v), v) for v in model.trainable_variables])   # decay only
        for v, old in zip(model.trainable_variables, before):
            name = v.path if hasattr(v, "path") else v.name
            if "kernel" in name:
                np.testing.assert_allclose(v.numpy(), old * (1 - 1e-2 * 0.5), rtol=1e-6, err_msg=name)
            else:
                np.testing.assert_array_equal(v.numpy(), old, err_msg=name)    # biases, alsing beta and gamma
        kernels = sum("kernel" in (v.path if hasattr(v, "path") else v.name) for v in model.trainable_variables)
        self.assertEqual(kernels, 3)                 # two hidden layers and the output layer


class Settings(unittest.TestCase):
    def test_the_proposal_and_its_companions(self):
        t = TrainingConfig.from_dict(dict(TRAINING, member_settings=PROPOSAL + [{"start": "warm", "weight_decay": 0.1}],
                                          member_epochs_limit=2.0, weight_decay=0.01))
        self.assertEqual(len(t.member_settings), 5)
        self.assertEqual(t.member_settings[2], {"lr_hold": 226, "lr_patience": 25, "input_scale": "prior"})
        self.assertEqual((t.member_epochs_limit, t.weight_decay), (2.0, 0.01))

    def test_defaults(self):
        t = TrainingConfig.from_dict(TRAINING)
        self.assertIsNone(t.member_settings)
        self.assertIsNone(t.member_epochs_limit)
        self.assertEqual(t.weight_decay, 0.01)             # the default since 1 December 2026: warm trainings only
        self.assertEqual(TrainingConfig.from_dict(dict(TRAINING, weight_decay=0)).weight_decay, 0.0)

    def test_a_member_s_weight_decay(self):
        # training.weight_decay acts on warm-started trainings only; a member's own value is its own, except a
        # start: warm member trained from random weights (no warm start this network), which has none.
        self.assertEqual(members.member_weight_decay({}, 0.01, warm=False), 0.0)
        self.assertEqual(members.member_weight_decay({"input_scale": "all"}, 0.01, warm=True), 0.0)
        self.assertEqual(members.member_weight_decay({"weight_decay": 0.05}, 0.01, warm=False), 0.05)
        self.assertEqual(members.member_weight_decay({"start": "warm"}, 0.01, warm=True), 0.01)
        self.assertEqual(members.member_weight_decay({"start": "warm", "weight_decay": 0.1}, 0.01, warm=True), 0.1)
        self.assertEqual(members.member_weight_decay({"start": "warm", "weight_decay": 0.1}, 0.01, warm=False), 0.0)

    def test_refused(self):
        bad = [dict(member_settings=[{"lr_hold": 226, "foo": 1}]), dict(member_settings=[]),
               dict(member_settings={"lr_hold": 3}), dict(member_settings=[{"input_scale": "box"}]),
               dict(member_settings=[{"lr_hold": -1}]), dict(member_settings=[{"lr_hold": 2.5}]),
               dict(member_settings=[{"lr_patience": 0}]), dict(member_settings=[{"lr_factor": 1.0}]),
               dict(member_settings=[{"weight_decay": -0.1}]), dict(member_settings=[{"start": "hot"}]),
               dict(member_settings=[{"random_start_weights": "first"}]),
               dict(member_settings=[{"start": "warm", "random_start_weights": "last"}]),
               dict(member_settings=[{"start": "warm"}], warm_start=False),
               dict(member_settings=[{"lr_hold": 226}], lr_schedule="none"),
               dict(member_settings=[{}], member_pilot=0), dict(member_settings=[{}], members=1, member_pilot=0),
               dict(member_settings=[{"lr_hold": True}]),
               dict(member_epochs_limit=0.5), dict(member_epochs_limit=2.0, members=1, member_pilot=0),
               dict(member_epochs_limit=2.0, lr_schedule="none"), dict(weight_decay=-1.0)]
        for extra in bad:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                TrainingConfig.from_dict(dict(TRAINING, **extra))

    def test_cycled_over_the_members(self):
        s = tuple(PROPOSAL)
        self.assertEqual([members.member_settings_for(s, k) for k in range(1, 6)], PROPOSAL + [{}])
        self.assertEqual(members.member_settings_for(None, 3), {})
        self.assertEqual(members.member_settings_for(s, 0), {})          # rank 0 keeps the run's settings
        got = members.member_settings_for(s, 2)
        got["lr_hold"] = 1                                                 # a copy: the config is unchanged
        self.assertEqual(s[1]["lr_hold"], 226)

    def test_a_member_schedule(self):
        run = dict(learning_rate=1e-4, n_epochs=5000, batch_size=128, validation_split=0.1, patience=250,
                   lr_schedule="plateau", lr_factor=0.3, lr_patience=75, lr_min=1e-6, lr_grace=100)
        same = members.member_schedule(run, {}, 0.0)
        self.assertEqual(same, dict(run, weight_decay=0.0))               # the run's, with no decay
        held = members.member_schedule(run, {"lr_hold": 226, "lr_patience": 25}, 0.01, epochs_limit=2.0)
        self.assertEqual((held["lr_hold"], held["lr_patience"], held["weight_decay"], held["n_epochs"]),
                         (226, 25, 0.01, 802))                          # 2 x the run's staircase of 401
        own_decay = members.member_schedule(run, {"weight_decay": 0.1}, 0.01)
        self.assertEqual(own_decay["weight_decay"], 0.1)
        augmented = members.member_schedule(dict(run, lr_patience=225), {"lr_hold": 226, "lr_patience": 25}, 0.0,
                                            schedule_factor=3.0)
        self.assertEqual((augmented["lr_hold"], augmented["lr_patience"]), (678, 75))
        self.assertEqual(run["lr_patience"], 75)                          # the run's schedule is not changed

    def test_scale_rows_carry_the_moments(self):
        rng = np.random.default_rng(5)
        x = rng.normal([1.0, -2.0, 10.0], [0.1, 3.0, 0.01], size=(1000, 3))
        lower, upper = np.array([0.0, -10.0, 9.0]), np.array([2.0, 6.0, 11.0])
        self.assertIsNone(members.scale_rows("rows", x, lower, upper))
        self.assertIsNone(members.scale_rows(None, x, lower, upper))
        for kind, mean, var in (("all", x.mean(0), x.var(0)),
                                ("prior", (lower + upper) / 2, (upper - lower) ** 2 / 12)):
            rows = members.scale_rows(kind, x, lower, upper)
            self.assertEqual(rows.shape, (2, 3))
            norm = tf.keras.layers.Normalization()
            norm.adapt(rows)
            np.testing.assert_allclose(np.asarray(norm.mean).ravel(), mean, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(np.asarray(norm.variance).ravel(), var, rtol=1e-4)
        with self.assertRaises(ValueError):
            members.scale_rows("box", x, lower, upper)

    def test_labels(self):
        self.assertEqual(members.settings_label({}), "the run's settings")
        self.assertEqual(members.settings_label({"lr_hold": 226, "input_scale": "prior"}),
                         "lr_hold 226, input_scale prior")


class MembersWithSettings(unittest.TestCase):
    """Members trained with settings of their own, as a member rank trains them (train_member)."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.x = rng.uniform(-1, 1, size=(400, 3)).astype(np.float32)
        cls.y = (-0.5 * 20 * (cls.x ** 2).sum(1)).astype(np.float32).reshape(-1, 1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.d = Path(cls.directory.name)
        warm = cls.task("warm_source", {}, dict(n_epochs=2))
        result = members.train_on_master(warm)
        assert result.get("error") is None, result
        cls.warm_path = warm["model_path"]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def task(cls, name, settings, schedule=None, **extra):
        run = dict(learning_rate=1e-3, n_epochs=30, batch_size=32, validation_split=0.2, patience=5,
                   lr_schedule="plateau", lr_factor=0.3, lr_patience=2, lr_min=1e-5, lr_grace=2)
        run.update(schedule or {})
        return dict(member=1, seed=7, threads=1, inputs=cls.x, targets=cls.y, selection_inputs=None,
                    selection_targets=None, background=None, restore_best=True,
                    model=dict(n_layers=2, n_neurons=16, activation="alsing"),
                    loss=dict(name="msre", sigma_level=3, chi2_dof=3, ess_floor=0.1),
                    schedule=members.member_schedule(run, settings, 0.0, extra.pop("epochs_limit", None)),
                    settings=settings, model_path=str(cls.d / f"{name}.keras"),
                    history_path=str(cls.d / f"{name}.csv"), **extra)

    def test_a_held_member_holds_its_rate(self):
        import pandas as pd

        task = self.task("held", {"lr_hold": 12, "lr_patience": 2})
        result = members.train_on_master(task)
        self.assertIsNone(result.get("error"), result.get("error"))
        self.assertEqual(result["settings"], {"lr_hold": 12, "lr_patience": 2})
        lr = pd.read_csv(task["history_path"])["learning_rate"].to_numpy()
        # the CSV's float may be 0.001 or float32's 0.0010000000474974513, by platform: compare to a tolerance
        self.assertTrue(np.allclose(lr[:12], 1e-3, rtol=1e-6, atol=0.0), lr[:14])

    def test_the_epochs_limit_stops_a_member(self):
        task = self.task("capped", {}, dict(n_epochs=5000, lr_patience=50, lr_grace=50), epochs_limit=1.0)
        self.assertEqual(task["schedule"]["n_epochs"], schedule_epochs(1e-3, 0.3, 50, 1e-5, 50))
        task["schedule"]["n_epochs"] = 7                      # a small cap stands in for the staircase's
        result = members.train_on_master(task)
        self.assertIsNone(result.get("error"), result.get("error"))
        self.assertEqual(result["epochs"], 7)

    def test_the_input_scale_and_the_warm_start(self):
        from model.network import load_model

        lower, upper = np.full(3, -4.0), np.full(3, 4.0)
        task = self.task("prior", {"input_scale": "prior", "start": "warm", "weight_decay": 0.1},
                         dict(n_epochs=2), scale_rows=members.scale_rows("prior", self.x, lower, upper),
                         warm_path=self.warm_path)
        task["restore_best"] = False
        result = members.train_on_master(task)
        self.assertIsNone(result.get("error"), result.get("error"))
        self.assertEqual(result["start"], "warm (network N - 1)")
        norm = [layer for layer in load_model(task["model_path"]).layers
                if isinstance(layer, tf.keras.layers.Normalization)][0]
        np.testing.assert_allclose(np.asarray(norm.variance).ravel(), np.full(3, 64.0 / 12.0), rtol=1e-5)
        # the warm start preserved the source's function before training: compare one epoch's change
        source = load_model(self.warm_path)
        self.assertLess(float(np.abs(source(self.x[:50]).numpy() - load_model(task["model_path"])(self.x[:50]).numpy()).mean()),
                        float(np.abs(self.y[:50]).mean()))


if __name__ == "__main__":
    unittest.main()
