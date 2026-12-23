import pandas as pd
import tensorflow as tf
from keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau


def save_history(history, path):
    from run.storage import atomic_path
    with atomic_path(path) as temporary:
        pd.DataFrame(history).to_csv(temporary, index=False)


# Variables that decoupled weight decay leaves alone: the Dense biases and the alsing
# activation's own two parameters (decaying beta would make the activation linear).
DECAY_EXCLUDED = ("bias", "beta", "gamma")


def build_optimizer(learning_rate, weight_decay=0.0):
    """Adam. The alternatives explored during development -- Muon, and an Adam variant
    carrying a K-FAC style input preconditioner -- are not included: Muon measured 10.6x
    slower per epoch on this architecture, and the preconditioner recovered only 11-55%
    of an effect that was itself harmful to the credible metric. See CHANGES.md.

    weight_decay > 0 (training.weight_decay, a member's settings): Keras's AdamW, Adam's betas
    and epsilon with a decoupled decay of the Dense kernels only (DECAY_EXCLUDED): every step takes
    weight_decay x learning rate x w off each kernel weight w, so the decay follows the schedule.
    0 is Adam exactly."""
    if not weight_decay:
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=float(weight_decay))
    optimizer.exclude_from_weight_decay(var_names=list(DECAY_EXCLUDED))
    return optimizer


# Keras's ReduceLROnPlateau's own threshold, which CLiENT's plateau schedule uses: an epoch is an
# improvement when the validation loss falls more than this below the best so far.
PLATEAU_MIN_DELTA = 1e-4


class PlateauRule:
    """ReduceLROnPlateau's rule (mode min, min_delta 1e-4, no cooldown) with a hold: after
    `patience` epochs in a row without an improvement a lowering is due, but one that falls due
    before the end of epoch `hold` waits until then and comes at that epoch's end if there has still
    been no improvement for `patience` epochs. step(value) takes one epoch's validation loss and
    says whether to lower the rate now. With hold <= patience it is Keras's rule exactly
    (tests/test_member_settings.py)."""

    def __init__(self, patience, hold=0, min_delta=PLATEAU_MIN_DELTA):
        if int(hold) != hold or hold < 0:
            raise ValueError(f"hold {hold}: a number of epochs, 0 or more")
        self.patience, self.hold, self.min_delta = int(patience), int(hold), abs(float(min_delta))
        self.best, self.wait, self.epoch = None, 0, 0

    def step(self, value):
        self.epoch += 1
        if self.best is None or value < self.best - self.min_delta:
            self.best, self.wait = value, 0
            return False
        self.wait += 1
        if self.wait >= self.patience and self.epoch >= self.hold:
            self.wait = 0
            return True
        return False


class LowerOnPlateauAfterHold(Callback):
    """ReduceLROnPlateau with PlateauRule deciding (a member's lr_hold, training.member_settings):
    the initial learning rate is held for at least `hold` epochs. It writes the learning rate into
    the epoch's logs as Keras's callback does (the history's learning_rate column).

    WHY (docs/members.md, "Members with different settings"). On a loss below 1e-4 CLiENT's plateau
    schedule is a fixed staircase that lowers the rate at epoch 76, before a training from random
    weights has formed the front that learns a comb of narrow peaks. Held for 226 epochs with
    lr_patience 25, the staircase still ends at epoch 401, and a training resolved a 10-peak comb at
    its threshold in 8 of 8 seeds (the plain schedule 1 of 16) at 1.06 times the work."""

    def __init__(self, factor, patience, min_lr, hold, verbose=1):
        super().__init__()
        self.rule = PlateauRule(patience, hold)
        self.factor, self.min_lr, self.verbose = float(factor), float(min_lr), verbose

    def on_epoch_end(self, epoch, logs=None):
        import numpy as np

        logs = logs if logs is not None else {}
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        logs["learning_rate"] = lr
        value = logs.get("val_loss")
        if value is None or not self.rule.step(float(value)):
            return
        if lr > np.float32(self.min_lr):
            new = max(lr * self.factor, self.min_lr)
            self.model.optimizer.learning_rate = new
            if self.verbose:
                print(f"\nEpoch {epoch + 1}: LowerOnPlateauAfterHold reducing learning rate to {new}.", flush=True)


def schedule_epochs(learning_rate, lr_factor, lr_patience, lr_min, lr_grace, lr_hold=0):
    """The epochs a plateau-schedule training runs when no epoch counts as an improvement (the
    staircase of the boosts' smooth runs, whose losses are below 1e-4): the rate lowered every
    lr_patience epochs, the first time at the end of epoch max(lr_hold, lr_patience + 1), until it
    reaches lr_min, then lr_grace more. 401 for CLiENT's runs (1e-4, 0.3, 75, 1e-6, 100); the unit
    of training.member_epochs_limit."""
    import math

    lowerings = max(0, math.ceil(math.log(lr_min / learning_rate) / math.log(lr_factor) - 1e-9))
    if lowerings == 0:
        return 1 + int(lr_grace)
    first = max(int(lr_hold), int(lr_patience) + 1)
    return first + int(lr_patience) * (lowerings - 1) + int(lr_grace)


class StopAfterScheduleExhausted(Callback):
    """EarlyStopping that does not start counting until the lr schedule bottoms out.

    A plain EarlyStopping cannot be used with an annealing schedule. Annealing does what
    it is meant to -- it smooths the loss curve -- and on a smooth, monotonically creeping
    curve a patience with min_delta=0 NEVER fires, because every epoch improves the best
    by some tiny amount and resets the counter. Measured: an annealed arm ran past 1500
    epochs while its fixed-lr twin stopped at 1184, so the two were being halted by
    different mechanisms and every epoch comparison between them was meaningless.

    A relative-improvement test does not fix it either. Simulated on two recorded annealed
    curves, "stop if the best has not improved by 1% over 50 epochs" never triggered on
    either: post-min_lr improvement is slow but genuinely monotone.

    So: let the schedule finish, then stop after a fixed grace period. Robust where "has
    it stopped improving" is not, because on these curves it does not stop improving.

    The grace period is a deliberate trade. Simulated on the same curves, stopping at
    min_lr + 100 saved ~99 epochs for a 1.11x val_loss cost -- and a 2.01x val_loss
    spread within the annealed family produced credible-metric medians of 0.0150 against
    0.0138, a 9% difference far below that metric's 0.025 noise floor. Grinding out the
    tail buys a number that does not predict the metric anyone cares about.
    """

    def __init__(self, lr_min, grace, verbose=1, restore=True):
        super().__init__()
        self.lr_min, self.grace, self.verbose, self.restore = lr_min, grace, verbose, restore
        self.best = float("inf")
        self.best_weights = None
        self.best_epoch = 0
        self.epoch_at_min = None

    def on_epoch_end(self, epoch, logs=None):
        val_loss = (logs or {}).get("val_loss")
        if val_loss is None:
            return
        if val_loss < self.best:
            self.best, self.best_epoch = val_loss, epoch
            self.best_weights = self.model.get_weights()
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        if lr <= self.lr_min * 1.01:
            if self.epoch_at_min is None:
                self.epoch_at_min = epoch
            elif epoch - self.epoch_at_min >= self.grace:
                self.model.stop_training = True
                if self.verbose:
                    print(f"\nStopping: lr reached {self.lr_min:g} at epoch "
                          f"{self.epoch_at_min + 1}, {self.grace} further epochs elapsed. "
                          + (f"Restoring best weights from epoch {self.best_epoch + 1}."
                             if self.restore else
                             f"Keeping the last weights (epoch {epoch + 1}); the lowest validation "
                             f"loss was at epoch {self.best_epoch + 1}."),
                          flush=True)

    def on_train_end(self, logs=None):
        if self.restore and self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def keeps_last_weights(warm_started, boost_phase, random_start_weights="last"):
    """Whether a training keeps the weights at the end of its schedule instead of the epoch of its
    lowest validation loss: a warm-started training of the boost phase always does, one from random
    weights in the boost phase unless training.random_start_weights is best. The ordinary loop never."""
    return bool(boost_phase and (warm_started or random_start_weights == "last"))


def build_callbacks(lr_schedule, lr_factor, lr_patience, lr_min, lr_grace, patience, restore_best=True, lr_hold=0):
    """ReduceLROnPlateau plus a schedule-gated stopper, or the plain EarlyStopping.

    lr_schedule 'plateau' anneals (a YAML without the key gets 'none'). On the 31D ridge at a matched epoch
    budget it gave 2.1x lower validation loss AND 2.4x better credible metric than a fixed
    rate in that dense-design experiment. Sparse 58D tests later worsened posterior
    accuracy: this is not a general recommendation; the default remains 'none'.
    The mechanism in the dense-design loss curve is visible: the
    coefficient of variation over the 250 epochs before the best epoch collapses from 124%
    to 24%, and the number of those epochs within 10% of the best rises from 2 to 97. At a
    fixed rate the optimiser was sampling from a wide noise ball and restore_best_weights
    was catching a lucky dip; annealed, it settles.

    lr_schedule 'none' restores the previous behaviour exactly.

    restore_best=False keeps the weights at the end (for a warm-started network
    of the boost phase, whose validation loss is an in-sample one at its first epochs).

    lr_hold > 0 (a member's settings, training.member_settings) holds the initial rate for at
    least that many epochs before the plateau rule may lower it (LowerOnPlateauAfterHold in place
    of ReduceLROnPlateau); 0, the default, is Keras's callback itself.
    """
    if lr_schedule == "none":
        return [EarlyStopping(monitor="val_loss", patience=patience,
                              restore_best_weights=restore_best, verbose=1)]
    if lr_schedule != "plateau":
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}: use 'plateau' or 'none'")
    if lr_hold:
        lower = LowerOnPlateauAfterHold(factor=lr_factor, patience=lr_patience, min_lr=lr_min, hold=lr_hold)
    else:
        lower = ReduceLROnPlateau(monitor="val_loss", factor=lr_factor, patience=lr_patience, min_lr=lr_min,
                                  verbose=1)
    return [lower, StopAfterScheduleExhausted(lr_min=lr_min, grace=lr_grace, restore=restore_best)]


def train_model(
    model,
    inputs,
    targets,
    loss,
    learning_rate,
    n_epochs,
    batch_size,
    validation_split,
    patience,
    lr_schedule="plateau",
    lr_factor=0.3,
    lr_patience=75,
    lr_min=1e-6,
    lr_grace=100,
    validation_data=None,
    restore_best=True,
    lr_hold=0,
    weight_decay=0.0,
):
    if lr_hold and lr_schedule != "plateau":
        raise ValueError(f"lr_hold needs lr_schedule plateau, not {lr_schedule!r}")
    model.compile(
        optimizer=build_optimizer(learning_rate, weight_decay),
        loss=loss,
        jit_compile=True,
    )

    history = model.fit(
        inputs,
        targets,
        epochs=n_epochs,
        batch_size=batch_size,
        validation_split=validation_split if validation_data is None else 0.0,
        validation_data=validation_data,
        verbose=2,
        callbacks=build_callbacks(lr_schedule, lr_factor, lr_patience,
                                  lr_min, lr_grace, patience, restore_best=restore_best, lr_hold=lr_hold),
    )

    # The epoch whose weights the model holds: the lowest validation loss, or the last.
    best_epoch_idx = min(
        range(len(history.history["val_loss"])),
        key=lambda i: history.history["val_loss"][i],
    ) if restore_best else len(history.history["val_loss"]) - 1
    metrics = {
        "epoch": best_epoch_idx + 1,
        "loss": float(history.history["loss"][best_epoch_idx]),
        "val_loss": float(history.history["val_loss"][best_epoch_idx]),
    }
    return history, metrics
