"""A point that the Cobaya model refuses with a logged error is a refused point: -inf.

With `stop_at_error: false` Cobaya turns an error inside a theory code or a likelihood into
a log-posterior of -inf, with one exception: its own "logged" errors always stop. One of
them depends on the point, not on the set-up. The DES Y1 likelihood needs P(k) up to
k = (l + 1/2) / chi(z) for l = 50 000 at its lowest redshift, Cobaya's interpolator
extrapolates to k = 3000 / Mpc and no further, and for H0 above about 90 the distance is
short enough to pass that ("Not possible to extrapolate to k=..."). A uniform design over a
box that reaches such cosmologies met it at 3% of its points and CLiENT, which does not
expect an exception from an evaluation, stopped the run (job 6842216).

refuse_logged_errors(truth) makes the likelihood object return -inf (and no derived values)
for such a point, so that every path that evaluates the truth (design, injection, batches,
boosts, the audit) treats it as it treats a point CAMB refuses. Each rank prints the first
error of every kind it meets. Programming errors (TypeError, KeyError, ...) still stop.
A log-posterior of NaN is a refused point too (-inf, or the refused value below). Cobaya passes
one on when a theory code returns spectra that are not finite: CLASS++ did at 0.02-0.09% of the
points of the SIDR + DRMD runs (delta_Neff < 0.05 with f_idm 0.1-0.8), points the same commit
computes normally on another machine. Passed on as NaN, CLiENT counts such a
point as one without a value, and a boost or a true check that meets one withholds every corrected
mode weight; as a refused point it has weight zero there, and is left out of training until the
setting below gives it a value.

CLIENT_REFUSED_VALUE (a number, in a run's job.env) goes one step further: every refused
point, whether it came back as -inf or as a logged error, gets that finite value instead and
so becomes a training point. Without it CLiENT drops refused points, the network learns
nothing where the likelihood cannot be evaluated, and where that is a quarter of the box it
puts its highest maxima there: the tempered chain follows, 92% of the first batch of job
6842481 was refused, and the loop made no progress. The value should lie below every value
the likelihood really takes in the box, so that a refused region is the worst there is; it is
an assumption about the run's objective (refused means hopeless), recorded with the run.
Until a value is set, refused points stay -inf and are dropped.

How low the value should be depends on the box, so a number chosen for one box is wrong for
the next: -250 000 was the median of one design and eight times the median of the same run in
a narrower box, where more than half of the first audit then went into refused regions.
CLIENT_REFUSED_VALUE=design takes it from the run's own design instead: the median of the
design's finite values, rounded down to three significant digits (design_value).
CLIENT_REFUSED_VALUE=design:Q takes the quantile Q of them (0 < Q < 1; smaller is lower). The
launcher sets it once, after the design, writes it to the run (refused_value.json) and a
continued run reads it there; until it is set a refused point is -inf, and the launcher gives
the design's refused points the value before CLiENT sees them (launch.py).

CLIENT_REFUSED_VALUE=auto:T, the default (unset is auto:0.05), lets the run decide. How much of
the design is refused says how much of the box the likelihood refuses, not whether that matters:
in the 21 runs of the H0 advent calendar it was 3.5% to 81%, 17.6% for LambdaCDM (SPT lensing
gives NaN near sigma8 = 1), as much in the runs that went well as in those that stalled. What
matters is whether the network puts its maxima where the likelihood refuses, and the batches of
the network's own points say that: the first acquisition was 0% refused in the 16 runs that went
well, and none of their acquisition or boost batches more than 0.4%; 81 to 100% in the four that
stalled (two for five and three iterations before they found their way, one until it was stopped,
one at its first). So the launcher reads the value off the design as
`design` does (its median), keeps it back (PENDING_FILE) and leaves refused points out; the first
acquisition or boost batch with more than the share T of its points refused switches the value
on for the rest of the run, that batch's refused points included, and the run keeps it
(refused_value.json, with the batch that did it). The design's own refused points stay out:
CLiENT has dropped them by then, and only its core could put them back. The design, injections
(80-100% refused in some of the calendar's runs that went well), the audit and the members'
calls do not decide. The default T = 0.05 lies in the middle, on a logarithmic scale, between
the largest share of the runs that went well (0.4%) and the smallest first batch of those that
stalled (81%), a factor of 12 from the one and 16 from the other. auto:1 never switches: refused
points are always dropped, as unset was before 3 December 2026. auto:0 switches at the first
refused point of such a batch.

CLIENT_REFUSED_AUDIT=1 (opt-in, with auto) lets the audit decide as well. The audit evaluates the
maxima of the network it has flagged, so a refused call there is a maximum of the network where
the likelihood refuses, and with the audit's default `failure_policy: skip` nothing removes it.
In one run of the advent calendar (the re-run of DM -> WDM + DR, December 2026; the numbers here
and below are from the report on the calendar's runs of 8 December 2026) every audit from
network 4 to 11 found maxima 1949 to 18 857 above the best true value at a corner of the box where
the likelihood refuses, 20 to 53 of its calls failed each time, and the acquisition and boost
batches stayed at 0 to 1% refused, so the value never switched and the loop was declared converged
with those maxima in the network. With the setting, the calls of one network's audit (stage
`audit/itN`) are counted together, and when more than the share T of them were refused the first
batch after that audit switches the value on, its own refused points included; the next audit then
meets a finite value at such a maximum, far below the network's, and corrects the network as it
does for any false maximum. The audit of a network decides only when it is complete, since its
first batches hold a handful of points. Without the setting the audit does not decide, as before:
of the calendar's runs that went well, six had refused audit calls (0.1 to 5.1% of them over the
run), and whether they would have switched under this rule has not been measured.
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np


# CLIENT_REFUSED_VALUE=auto (and unset): the share of a batch above which the value is switched on.
AUTO_SHARE = 0.05
# The batches that decide it: the points the network chose, an acquisition's or a boost's (CLiENT's
# call journal names its stages so: run/objective_calls.py, client.py).
SWITCH_STAGES = re.compile(r"(acquisition|boost)/it\d+")
# The audit of one network (client.py names the stage so); it decides only with CLIENT_REFUSED_AUDIT=1.
AUDIT_STAGE = re.compile(r"audit/it\d+")
# In the run, beside refused_value.json: an automatic run's value while it is not yet in force.
PENDING_FILE = "refused_value_pending.json"


def refused_setting():
    """CLIENT_REFUSED_VALUE: a finite number, ("design", Q): the quantile Q of the design's finite
    values, or ("auto", T): that value with Q = 0.5, switched on by the first batch of the network's
    points with more than the share T refused. Unset is ("auto", AUTO_SHARE)."""
    text = (os.environ.get("CLIENT_REFUSED_VALUE") or "").strip()
    if not text:
        return ("auto", AUTO_SHARE)
    if text.lower().startswith("auto"):
        _, colon, share = text.partition(":")
        share = float(share) if colon else AUTO_SHARE
        if not 0 <= share <= 1:
            raise ValueError(f"CLIENT_REFUSED_VALUE=auto:T needs 0 <= T <= 1, not {text!r}")
        return ("auto", share)
    if text.lower().startswith("design"):
        _, colon, quantile = text.partition(":")
        quantile = float(quantile) if colon else 0.5
        if not 0 < quantile < 1:
            raise ValueError(f"CLIENT_REFUSED_VALUE=design:Q needs 0 < Q < 1, not {text!r}")
        return ("design", quantile)
    value = float(text)
    if not np.isfinite(value):
        raise ValueError(f"CLIENT_REFUSED_VALUE must be a finite number, design[:Q] or auto[:T], not {text!r}")
    return value


def audit_decides():
    """CLIENT_REFUSED_AUDIT=1: with CLIENT_REFUSED_VALUE=auto, a network's audit with more than the share T of
    its calls refused switches the value on as well (the module text). Unset or 0: the audit does not decide."""
    text = (os.environ.get("CLIENT_REFUSED_AUDIT") or "").strip().lower()
    if text in ("", "0", "false", "no"):
        return False
    if text in ("1", "true", "yes"):
        return True
    raise ValueError(f"CLIENT_REFUSED_AUDIT must be 1 or 0, not {text!r}")


def audit_tally(tally, stage, values):
    """Add one batch of an audit to `tally`, {stage: [calls, refused]} (changed in place and returned). A batch of
    another stage, or an empty one, adds nothing."""
    values = np.asarray(values, float)
    if AUDIT_STAGE.fullmatch(stage or "") and values.size:
        targets = values.reshape(len(values), -1)[:, 0]
        entry = tally.setdefault(stage, [0, 0])
        entry[0] += int(len(targets))
        entry[1] += int(np.count_nonzero(~np.isfinite(targets)))
    return tally


def audit_switch(tally, stage, pending):
    """The record of refused_value.json when a finished audit switches an automatic run's value on, or None.
    `tally` (audit_tally) holds the audits since the last batch that was not an audit's; `stage` is the batch at
    hand, so an audit of another stage is complete. The latest one with more than the pending record's threshold
    of its calls refused decides; `applied_at` names the batch whose refused points are the first to carry it."""
    if pending is None or not tally:
        return None
    for name in sorted(tally, key=lambda k: int(k.rsplit("it", 1)[1]), reverse=True):
        calls, count = tally[name]
        if name != stage and calls and count / calls > pending["threshold"]:
            return dict(pending, switched=dict(stage=name, points=int(calls), refused=int(count), share=count / calls,
                                               applied_at=stage))
    return None


def setting_text(setting):
    """A setting as CLIENT_REFUSED_VALUE would give it, for the records: it reads back as itself,
    to the last digit (a continued run is compared with it exactly)."""
    return f"{setting[0]}:{setting[1]!r}" if isinstance(setting, tuple) else repr(setting)


def refused_value():
    """The fixed finite value of a refused point, or None (still to be read off a design, or switched on)."""
    setting = refused_setting()
    return setting if isinstance(setting, float) else None


def design_value(values, quantile=0.5):
    """The refused value read off a design's true values: their quantile (finite ones only),
    rounded down to three significant digits. A typical bad point of the box: low enough for
    the tempered chain to stay away, not a cliff below everything the likelihood really takes.
    The rounding keeps it apart from every real value, which the journal and the report use
    to count refused points."""
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("the design has no finite value to take the refused value from")
    raw = float(np.quantile(finite, quantile))
    unit = 10.0 ** (math.floor(math.log10(abs(raw))) - 2) if raw != 0 else 1.0
    value = math.floor(raw / unit) * unit
    while np.any(finite == value):
        value -= unit
    return float(value), raw


def pending_record(values, setting):
    """An automatic run's record after its design (PENDING_FILE): the value its refused points get
    once a batch switches it on, read off the design's finite values as `design` reads it, and the
    design's numbers. None when the design has no finite value to read it off."""
    values = np.asarray(values, float)
    refused = ~np.isfinite(values)
    if refused.all():
        return None
    value, raw = design_value(values)
    return dict(setting=setting_text(setting), threshold=float(setting[1]), value=value, quantile=0.5,
                quantile_value=raw, design_points=int(len(values)), design_refused=int(refused.sum()),
                design_best=float(values[~refused].max()), design_worst=float(values[~refused].min()))


def switch(values, stage, pending):
    """The record of refused_value.json when this batch switches an automatic run's value on, or None.
    It does when the batch is of the network's own points (an acquisition's or a boost's, SWITCH_STAGES)
    and more than the pending record's threshold of them came back without a finite value."""
    if pending is None or not SWITCH_STAGES.fullmatch(stage or ""):
        return None
    values = np.asarray(values, float)
    if not len(values):
        return None
    count = int(np.count_nonzero(~np.isfinite(values)))
    share = count / len(values)
    if share <= pending["threshold"]:
        return None
    return dict(pending, switched=dict(stage=stage, points=int(len(values)), refused=count, share=share))


def automatic_step(setting, value, pending, new_run, stage, values, audits=None):
    """Rank 0's step for one batch under CLIENT_REFUSED_VALUE=auto (launch.py), before CLiENT sees
    it: ("pending", record) after a new run's design (record None when it has no finite value),
    ("switch", record) when the batch switches the value on, its refused points then carrying it in
    `values` (changed in place; the first column when there are derived ones), or (None, None).
    new_run: the run has not had its design yet. Any other setting, or a value already set, does
    nothing; nor does an empty batch (the selector can choose no point).
    audits: with CLIENT_REFUSED_AUDIT=1, the tally of the audits since the last batch (audit_tally).
    A finished audit with more than the threshold refused switches the value on at this batch
    (audit_switch), whatever the batch's own share and stage; the batch's own share decides first."""
    if not (isinstance(setting, tuple) and setting[0] == "auto") or value is not None:
        return None, None
    targets = values.reshape(len(values), -1)[:, 0] if values.size else np.empty(0)
    if new_run:
        return ("pending", pending_record(targets, setting)) if stage == "initial/design" else (None, None)
    record = switch(targets, stage, pending) or audit_switch(audits, stage, pending)
    if record is None:
        return None, None
    targets[~np.isfinite(targets)] = record["value"]
    return "switch", record


def switched_iteration(record):
    """The network whose batch switched an automatic run's value on (its refused_value.json), or
    None (a value set from the start). The batch is in the training set of the network after it.
    A network's audit that switched it on (CLIENT_REFUSED_AUDIT=1) comes before that network's batch,
    the first to carry the value, so the same training set holds it."""
    match = re.fullmatch(r"(acquisition|boost|audit)/it(\d+)", ((record or {}).get("switched") or {}).get("stage") or "")
    return int(match.group(2)) if match else None


def switch_held(record, run_dir):
    """Whether the run still holds the batch that switched its value on: the training set of the
    next network, whole or as the rows it added (run/layout.py). A recovery (an acquisition not
    committed) or a rewind sets that set aside, and the run is to wait again. A value set from the
    start always holds."""
    iteration = switched_iteration(record)
    if iteration is None:
        return True
    folder = Path(run_dir) / "training_data"
    return any((folder / f"{name}_it_{iteration + 1}.csv").exists() for name in ("data", "added"))


def continued(setting, record, pending):
    """(value, pending record) a continued run goes on with, from the setting it is given and its two
    records (refused_value.json, PENDING_FILE; None when absent). value None: none to set now. A run
    keeps what it was started with: another setting stops it (RuntimeError)."""
    if record is not None:
        if isinstance(setting, tuple) or np.isclose(setting, record["value"], rtol=1e-9, atol=0):
            return float(record["value"]), None
        raise RuntimeError(f"the run was started with the refused value {record['value']:g}; "
                           f"CLIENT_REFUSED_VALUE is {setting_text(setting)}")
    if pending is not None:
        if isinstance(setting, tuple) and setting[0] == "auto" and setting[1] == pending["threshold"]:
            return None, pending
        raise RuntimeError(f"the run was started with CLIENT_REFUSED_VALUE={pending['setting']} and no batch has switched "
                           f"its value on: continue it with that setting (unset is auto:{AUTO_SHARE:g}), "
                           f"not {setting_text(setting)}")
    if isinstance(setting, tuple) and setting[0] == "design":
        raise RuntimeError("CLIENT_REFUSED_VALUE=design, but the run has no refused_value.json to continue with: "
                           "give the number the run was started with")
    return None, None             # started before these records: as it was, at a number given now


def read_record(path):
    """The refused value a run was given (refused_value.json), or None when there is no such file."""
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):      # absent, or another rank is still writing it
        return None


def write_record(path, record):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    temporary.write_text(json.dumps(record, indent=1) + "\n")
    temporary.replace(path)


def refuse_logged_errors(truth, rank=0, label="[launch]", value_file=None):
    """value_file: where, with CLIENT_REFUSED_VALUE=design, this rank finds the value once it
    has been set (rank 0 writes it after the design)."""
    from cobaya.log import LoggedError

    loglkl, loglkl_and_derived = truth.loglkl, truth.loglkl_and_derived
    kinds = {}
    setting = refused_setting()
    known = {"value": setting if isinstance(setting, float) else None}

    def set_value(value):
        known["value"] = truth.refused_value = float(value)

    def settle(value):
        if np.isfinite(value):
            return value
        if np.isnan(value):            # a theory code's output that is not finite: a refused point too
            kinds["NaN"] = kinds.get("NaN", 0) + 1
            if kinds["NaN"] == 1:
                print(f"{label} rank {rank}: the likelihood returns NaN at a point (a theory code's output not finite); "
                      "it and later ones count as refused points", flush=True)
            value = -np.inf
        if known["value"] is None and value_file is not None and isinstance(setting, tuple):
            record = read_record(value_file)
            if record is not None:
                set_value(record["value"])
        return value if known["value"] is None else known["value"]

    def note(error):
        kind = re.sub(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", "#", str(error))[:160]
        kinds[kind] = kinds.get(kind, 0) + 1
        if kinds[kind] == 1:
            print(f"{label} rank {rank}: the likelihood refuses a point with a logged error; it and later ones "
                  f"of this kind count as -inf: {error}", flush=True)

    def tolerant_loglkl(x):
        try:
            return settle(loglkl(x))
        except LoggedError as error:
            note(error)
            return settle(-np.inf)

    def tolerant_loglkl_and_derived(x):
        try:
            value, derived = loglkl_and_derived(x)
            return settle(value), derived
        except LoggedError as error:
            note(error)
            return settle(-np.inf), np.full(truth.n_derived, np.nan)

    truth.loglkl, truth.loglkl_and_derived = tolerant_loglkl, tolerant_loglkl_and_derived
    truth.refused_kinds = kinds
    truth.refused_setting = setting
    truth.refused_value = known["value"]
    truth.set_refused_value = set_value
    return truth
