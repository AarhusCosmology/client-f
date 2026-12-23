from dataclasses import dataclass, fields
from typing import get_args
import math

import yaml


def _validate_mapping(cls, data):
    """Validate before coercion; scientific-notation YAML strings remain numeric."""
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__} must be a mapping")
    schema = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(schema)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}; check spelling or migrate obsolete settings")
    nonnegative = {'n_inject', 'n_layers', 'burn_in', 'start_iteration', 'starts', 'k',
                   'lr_grace', 'patience', 'seed'}
    positive = {'n_samples', 'n_append', 'n_neighbors', 'target_temperature', 'pool_factor',
                'batch_size', 'n_neurons', 'learning_rate', 'sigma_level', 'n_epochs',
                'temperature', 'n_walkers', 'n_steps', 'chunk_size',
                'thin', 'lr_patience', 'lr_min', 'n_sigma', 'max_iterations',
                'consecutive', 'threshold', 'n', 'walkers', 'cool_steps', 'steps', 'components',
                'barrier', 'candidate_barrier', 'tau', 'fraction', 'rounds', 'epochs', 'fit_window'}
    for name, value in data.items():
        typ = schema[name].type
        kinds = get_args(typ) or (typ,)
        if value is None:
            if type(None) not in kinds and schema[name].default is not None:
                raise ValueError(f"{cls.__name__}.{name} cannot be null")
            continue
        if bool in kinds and type(value) is not bool:
            raise ValueError(f"{cls.__name__}.{name} must be a YAML boolean, true or false")
        if str in kinds and isinstance(value, str):
            continue                      # a word the setting allows; its class checks which (before the
                                          # integer check: an integer-or-word setting, keep_cores: auto)
        if int in kinds and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{cls.__name__}.{name} must be an integer")
        if float in kinds or int in kinds:
            if isinstance(value, bool):
                raise ValueError(f"{cls.__name__}.{name} must be numeric, not boolean")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{cls.__name__}.{name} must be numeric") from exc
            if not math.isfinite(number):
                raise ValueError(f"{cls.__name__}.{name} must be finite")
            if name in positive and number <= 0 or name in nonnegative and number < 0:
                raise ValueError(f"{cls.__name__}.{name} is outside its allowed range")
            if name in {'validation_split', 'lr_factor'} and not 0 < number < 1:
                raise ValueError(f"{cls.__name__}.{name} must be between zero and one")
            if name == 'min_share' and not 0 <= number < 1:       # zero: every group of walkers is a mode
                raise ValueError(f"{cls.__name__}.{name} must be at least zero and below one")
            if name in {'msre_ess_floor', 'failure_training_fraction'} and not 0 <= number <= 1:
                raise ValueError(f"{cls.__name__}.{name} must be between zero and one inclusive")
    choices = {'wrapper': {'cobaya', 'montepython', 'derived_coordinates'},
               'sampler': {'aies'}, 'metric': {'gaussian_posterior_drift', 'tempered_batch_scatter'},
               'sampling_strategy': {'lhs', 'sobol', 'uniform'}}
    if cls.__name__ == "BoostConfig":   # the boost's mode chain may also be HMC (sampling/hmc.py)
        choices['sampler'] = {'aies', 'hmc'}
    for name, allowed in choices.items():
        if name in data and data[name] not in allowed:
            raise ValueError(f"{cls.__name__}.{name}: expected one of {sorted(allowed)}")
    if 'identity_files' in data and data['identity_files'] is not None:
        if not isinstance(data['identity_files'], list) or not all(isinstance(p, str) for p in data['identity_files']):
            raise ValueError('likelihood.identity_files must be a list of file paths')
    if 'lr_schedule' in data and data['lr_schedule'] not in ('none', 'plateau'):
        raise ValueError('lr_schedule must be none or plateau')
    if cls.__name__ == 'SamplingConfig':
        if data.get('n_walkers', 2) % 2:
            raise ValueError('sampling.n_walkers must be even')
        if data.get('thin', 1) > data.get('n_steps', 1):
            raise ValueError('sampling.thin must not exceed n_steps')


@dataclass(frozen=True)
class LikelihoodConfig:
    wrapper: str
    input: str
    identity_files: list[str] | None = None  # extra objective code/data files to hash on resume

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        return cls(
            wrapper=str(d["wrapper"]),
            input=str(d["input"]),
            identity_files=d.get("identity_files"),
        )


@dataclass(frozen=True)
class PriorConfig:
    n_samples: int
    sampling_strategy: str
    n_sigma: float | None
    # Extra initial points drawn from the Gaussian implied by the quadratic response
    # surface, at the acquisition temperature; each costs one true likelihood call.
    # Default off: it measurably speeds convergence but did not improve the credible
    # metric on the analytic targets. All real runs have used it.
    n_inject: int = 0

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        n_sigma = d.get("n_sigma")
        return cls(
            n_samples=int(d["n_samples"]),
            sampling_strategy=str(d["sampling_strategy"]),
            n_sigma=None if n_sigma is None else float(n_sigma),
            n_inject=int(d.get("n_inject", 0)),
        )


@dataclass(frozen=True)
class AuditConfig:
    """acquisition.audit: true evaluations at the network's own maxima, after every training
    and before the acquisition chain (training/audit.py, docs/audit_optima.md). Absent (the
    default): no audit, and the loop is exactly as it was."""

    tau: float = 10.0  # a maximum is flagged when predicted this far above the best true value
    fraction: float = 0.1  # true evaluations per iteration: at most this fraction of the batch (n_append)
    rounds: int = 5  # at most this many rounds per iteration
    k: int = 0  # true evaluations per round (the highest flagged maxima); 0: fraction * n_append / rounds
    epochs: int = 30  # fine-tune after each round
    learning_rate: float = 1e-5
    starts: int = 0  # uniform starts of the search, and as many random vertices; 0: 128 per parameter
    steps: int = 400  # ascent steps of the search
    fit_window: float = 100.0  # the fit check uses points within this of the best true value
    start_iteration: int = 0  # first iteration whose network is audited
    failure_policy: str = "skip"  # or "penalize": bounded probes then a training-only constraint
    failure_probes: int = 3  # strictly fewer than five, no recursive retries
    failure_radius: float = 0.001  # per-coordinate prior-box fraction
    failure_penalty: float = 1000.0  # log-units below the best genuine value
    failure_training_fraction: float = 0.1  # minimum synthetic rows / genuine training rows
    chain: bool = False  # in a boost iteration, also look where the cooled walkers of the tempered chain climb to
    # Opt-in, with `chain`: after the search for maxima, in a boost iteration, this many of the
    # cooled T = 1 walkers of the network's tempered chain (where the boost's chains start)
    # are evaluated. When the network is above the truth there by more than
    # posterior_tolerance on average, it is fine-tuned on them and the check is repeated, at
    # most posterior_rounds times. A network can be wrong where its posterior is without a
    # maximum above the best: in the axion run, plateaus some 10 too high drew a third of a
    # boost (docs/audit_optima.md, "The posterior pilot"). 0: no pilot.
    posterior: int = 0
    posterior_tolerance: float = 2.0  # log-units, the network's mean excess over the truth there
    posterior_rounds: int = 2
    # Opt-in, under MPI: the climbs of a search are shared among the ranks, which otherwise wait
    # while rank 0 searches (training/audit_search.py). `all` (or true): every rank; a number:
    # at most that many ranks, rank 0 included; 0 (the default): rank 0 alone, as before. Stored
    # as a number, -1 for all. The maxima found are the same up to rounding, so a run with the
    # key is not digit for digit the run without it. Every rank that takes part runs TensorFlow
    # (with one thread, about 1 GB of memory each as measured on a laptop), where otherwise only
    # rank 0 and the members' ranks do (docs/audit_optima.md, "The search on several ranks").
    search_ranks: int = 0

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return None
        if isinstance(d, dict) and "search_ranks" in d:
            asked = d["search_ranks"]
            if asked is True or asked == "all":
                d = dict(d, search_ranks=-1)
            elif asked is False:
                d = dict(d, search_ranks=0)
            elif isinstance(asked, bool) or not isinstance(asked, int) or asked < -1:   # -1: all, as stored
                raise ValueError("acquisition.audit.search_ranks: all (or true), a number of ranks, or 0 (false)")
        _validate_mapping(cls, d)
        defaults = cls()
        if "failure_probes" in d and (isinstance(d["failure_probes"], bool)
                                      or not isinstance(d["failure_probes"], int)):
            raise ValueError("acquisition.audit.failure_probes must be an integer from 1 to 4")
        out = cls(**{k: type(getattr(defaults, k))(v) for k, v in d.items()})
        if out.posterior < 0 or out.posterior_tolerance <= 0 or out.posterior_rounds < 1:
            raise ValueError("acquisition.audit: posterior >= 0, posterior_tolerance > 0, posterior_rounds >= 1")
        if out.posterior and not out.chain:
            raise ValueError("acquisition.audit.posterior needs acquisition.audit.chain: true "
                             "(the walkers it evaluates are the chain search's)")
        if (out.failure_policy not in ("skip", "penalize") or not 1 <= out.failure_probes <= 4
                or not math.isfinite(out.failure_radius) or not 0 < out.failure_radius <= .01
                or not math.isfinite(out.failure_penalty) or out.failure_penalty <= 0
                or not math.isfinite(out.failure_training_fraction)
                or not 0 <= out.failure_training_fraction <= 1):
            raise ValueError("acquisition.audit: failure_policy skip/penalize; failure_probes 1..4; "
                             "0 < failure_radius <= 0.01; finite failure_penalty > 0; "
                             "0 <= failure_training_fraction <= 1")
        if (out.tau <= 0 or out.fraction <= 0 or out.k < 0 or out.rounds < 1 or out.epochs < 1
                or out.learning_rate <= 0 or out.starts < 0 or out.steps < 1
                or out.fit_window <= 0 or out.start_iteration < 0):
            raise ValueError(
                "acquisition.audit: tau, fraction, learning_rate, fit_window > 0; rounds, "
                "epochs, steps >= 1; k, starts, start_iteration >= 0")
        return out

    def per_round(self, n_append):
        """True evaluations per round for a batch of n_append points."""
        return self.k or max(1, round(self.fraction * n_append / self.rounds))


@dataclass(frozen=True)
class BoostConfig:
    """acquisition.boost: from `start_iteration` on, an iteration's new training points are `n`
    posterior samples of the network (T = 1) in place of the tempered batch, the same number
    from every mode (dataset/boost.py, sampling/modes.py, docs/boost.md). Absent (the default):
    no boost, and the loop is exactly as it was."""

    n: int  # true evaluations per boost, shared equally among the modes found
    # The first iteration whose acquisition is a boost. With convergence.metric:
    # tempered_batch_scatter and no -i, the boosts begin as soon as the ordinary loop has
    # converged, and this is the latest iteration at which they begin.
    start_iteration: int
    barrier: float = 4.0  # log-units: maxima joined by a straight path that dips less are one mode
    min_share: float = 0.02  # a mode needs this share of the cooled walkers
    walkers: int = 512  # ensemble for cooling and for the chain of each mode
    cool_steps: int = 2000  # steps at each temperature on the way down
    steps: int = 10000  # steps of each mode's T = 1 chain (a fifth more as burn-in)
    components: int = 6  # Gaussians in the mixture that each mode's evidence is bridged to
    density_filter: bool = False  # T=1 density-deficit selection
    pool_factor: int = 20  # disjoint candidate pool for filtered boosts
    # Opt-in, both off by default (docs/boost.md, "Background and region").
    # "quadratic": from the first training that holds boost points, the network is a fixed
    # concave quadratic plus a network trained on the difference; that first training starts
    # from random weights, later ones warm-start with the quadratic unchanged.
    background: str | None = None
    # With background quadratic: how the quadratic is fitted. "crude": as above, the mean and
    # covariance of the rows within T * ndim of the best and one scale (model/network.py
    # fit_background). "least_squares": the injection's least-squares quadratic, fitted to the
    # rows within background_window * T * ndim / 2 of the best, at least three per coefficient,
    # as the injection selects them (fit_background_least_squares). On the 58-parameter Gaussian the crude fit
    # left the network a quadratic correction of 1.6 rms at the posterior (20 November 2026).
    background_fit: str = "crude"
    # With background_fit least_squares: the rows fitted are those within this many T * ndim / 2
    # of the best (at least three per coefficient), as the injection's window. 16, the
    # injection's, takes nearly every tempered row at T = 7; on a Euclid network truth 1 left
    # 2.4 rms at the posterior, 16 left 8.1 and the crude fit 10.4 (20 November 2026).
    background_window: float = 16.0
    # A number > 1 (2 is the measured setting): chains, the boost's own sampling and the
    # audit's searches see the network only inside the region the boost points reach, this
    # many times as far as the farthest of them (sampling/region.py). null: no region.
    region: float | None = None
    # Opt-in, with `region`. A number in (0, 1]: each cloud of the region reaches as far as this
    # quantile of its points' distances from its centre instead of the farthest point. In the
    # axion run one far boost point doubled the reach (9.7 to 18.2) and let a false peak in;
    # the 99.9% point stayed at 7.3 to 7.6. null: the farthest.
    region_quantile: float | None = None
    # Opt-in, with `region`. A number >= 1: from the first training after the boosts' start on,
    # the network is trained only on the points inside an ellipsoid, this many times as far as
    # the farthest of the points within T * ndim of the best at that training (the points the
    # quadratic background is fitted to; training/domain.py). The ellipsoid is fixed from then
    # on (boost/train_domain_it_N.npz); the other points stay in the training set's files. Far
    # points set the network's output scale: 52 280 log-units with them, 22 without, in the
    # axion run, whose oscillations are a few units. null: every point.
    train_domain: float | None = None
    # Opt-in. A number in (0, 1), 0.1 the tested setting: the modes are decided by measured
    # mixing instead of the fixed `barrier`. Maxima are grouped into candidate basins with
    # `candidate_barrier`, a free T = 1 chain of `steps` is run, and two basins are one mode
    # when the memory of which one a walker started in is at most this after the chain
    # (sampling/modes.py, docs/boost.md). null: the fixed barrier.
    mixing: float | None = None
    candidate_barrier: float = 1.0  # log-units; dips under it are the network's own wiggles
    # Opt-in. A number of log-units: a mode whose highest maximum lies more than this below the
    # highest mode's is left out of the boost before its chain is run (sampling/modes.py). A
    # mode that deep carries no posterior weight, and the boost would give it as many points as
    # the posterior: in the axion run a first boost, searched over the whole box, spent half its
    # points in a "mode" 1030 below, where the likelihood refused every one. "auto": T * ndim / 2
    # with T = sampling.temperature (84 for the axion run's 24 parameters). null: every mode.
    mode_depth: float | str | None = None
    # Opt-in. A weight in (0, 1]: a mode whose weight (the network's, from the per-mode
    # evidences) is at least this gets the same share of a boost as the others; a lighter
    # mode gets that share times its weight over this floor (dataset/boost.py, mode_shares).
    # With min_share 0.005 the H0WC axion run's network 8 found two modes of 1.3% and 1.1%,
    # one of them false, and the equal shares gave them 85% of the boost (30 October 2026);
    # with 0.1 they would have had 13% and 11% of an equal share. null: every mode the same
    # share.
    balance_floor: float | None = None
    # Opt-in. "ensembles": each mode's chain runs as independent AIES ensembles (a walker's
    # partners from its own ensemble only, the same number of network calls), and its bridge
    # ln Z fits the mixture to half of the ensembles and bridges with the others, each way in
    # turn (sampling/modes.py). The walkers of one AIES chain are coupled through the stretch
    # move, so a mixture fitted to a random half of them sits a little high at the other half's
    # samples and the estimate reads low: by 0.0035 on 44-parameter Gaussians, by 0.007-0.009
    # (about its error) on network 14 of the Euclid CLOE LCDM run; with ensembles no bias
    # (5 December 2026, docs/boost.md "Weights"). "walkers": random halves of the walkers.
    bridge_split: str = "walkers"
    # With bridge_split: ensembles, 2 or 4 ensembles; null: 4 where each keeps at least 2 * ndim
    # of the boost's walkers (512 walkers: up to 64 parameters), else 2.
    bridge_ensembles: int | None = None
    # Opt-in: the run ends once this many boosts have been acquired and the network trained on
    # them has been sampled. For a run that hands over to its boosts by itself
    # (convergence.metric: tempered_batch_scatter), whose length is not known beforehand.
    # Ignored when the number of iterations is given on the command line (-i). null: the
    # run's last iteration decides, as before.
    boosts: int | None = None
    # Opt-in. "hmc": each mode's T = 1 chain is the walkers as independent HMC chains on the
    # network (sampling/hmc.py): a dense mass matrix from the chains' own covariance, the step size
    # and trajectory length tuned in the warm-up, the box's walls reflecting. hmc_iterations after
    # hmc_warmup, every iteration stored (500 is as many rows as AIES's 10 000 steps thinned by 20).
    # The cooling, climbs and mixing test stay AIES. AIES's autocorrelation time grows as about
    # 5.2 D^1.35 steps (4840 at 160 parameters), so its 10 000 steps missed ln Z by 0.17 at 80D and
    # by 10 at 160D on twisted Gaussians (6 December 2026); see sampling/hmc.py for HMC's.
    # "aies": the default, as before.
    sampler: str = "aies"
    hmc_iterations: int = 500
    hmc_warmup: int = 300
    # An HMC chain runs in blocks of hmc_iterations until three checks between its independent
    # walkers pass (no walker's mean log density an outlier, no memory between the chain's halves,
    # no common drift; sampling/hmc.py walker_settling), at most this many blocks; only the last
    # block is kept. 1: one block, as before. On batch 1's 160-parameter F2 network 10 (7 December
    # 2026) the cooling left walkers in the quartic tails that 500 iterations did not bring in:
    # ln Z 0.34 low, unseen in the chain's autocorrelation time and acceptance; 3000 iterations
    # matched a 600 000-step AIES reference.
    hmc_max_blocks: int = 10
    # A mode whose HMC warm-up needs more leapfrog steps per iteration than this (from its second
    # metric window on, or for the chain itself) is run by AIES instead, as with sampler: aies; null:
    # never. On the axion truth's network 10 (7 December 2026) four modes of 0.03-0.3% of the
    # evidence, slivers of region next to the main mode, took HMC steps of 0.001 against its 0.17:
    # 125 leapfrog steps per iteration against 5, none settled, and the boost stalled. The published
    # networks' modes needed 2-34.
    hmc_fallback_leapfrog: float | None = 64.0
    # How the cooled walkers climb to their maxima (the boost's mode search, the mixing test and
    # the audit's chain search; sampling/modes.py climb). "whitened" (the default since 7 December
    # 2026): Adam in coordinates whitened by the walkers' own mean and covariance. "box": Adam in
    # box units, as before. On rotated posteriors whose widths differ a hundredfold (twisted
    # Gaussians, box +-10 marginal sd) the box-unit climbs from 512 exact posterior draws ended a
    # median 16 log-units under the maximum at 40 parameters with one twisted pair (3 of 512
    # within the barrier of 4): those runs' boosts dropped 400-500 of their 512 walkers and found
    # no mode in 17 of 30 iterations. Whitened, every climb ended within the barrier at 10 to 160
    # parameters, the median within 1e-7 of the maximum. Euclid CLOE in its physical box (+-10 marginal Fisher sigma) dropped
    # 200-283 of 512 walkers at boosts 2 to 5; with its nuisances whitened in the likelihood, none.
    climb: str = "whitened"

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return None
        _validate_mapping(cls, d)
        if d.get("sampler", "aies") not in ("aies", "hmc"):
            raise ValueError("acquisition.boost.sampler must be 'aies' or 'hmc'")
        if d.get("climb", "whitened") not in ("whitened", "box"):
            raise ValueError("acquisition.boost.climb must be 'whitened' or 'box'")
        if ({"hmc_iterations", "hmc_warmup", "hmc_max_blocks", "hmc_fallback_leapfrog"} & set(d)
                and d.get("sampler", "aies") != "hmc"):
            raise ValueError("acquisition.boost.hmc_iterations, hmc_warmup, hmc_max_blocks and hmc_fallback_leapfrog "
                             "need acquisition.boost.sampler: hmc")
        limit = d.get("hmc_fallback_leapfrog", 64.0)
        if limit is not None and (isinstance(limit, (bool, str)) or not float(limit) >= 1):
            raise ValueError("acquisition.boost.hmc_fallback_leapfrog must be a number of at least 1 or null")
        for key, least in (("hmc_iterations", 10), ("hmc_warmup", 20), ("hmc_max_blocks", 1)):
            if key in d and (isinstance(d[key], (bool, str, float)) or d[key] is None or int(d[key]) < least):
                raise ValueError(f"acquisition.boost.{key} must be an integer of at least {least}")
        missing = {"n", "start_iteration"} - set(d)
        if missing:
            raise ValueError(f"acquisition.boost needs {sorted(missing)}")
        kinds = {name: field.type for name, field in cls.__dataclass_fields__.items()}
        if "density_filter" in d and not isinstance(d["density_filter"], bool):
            raise ValueError("acquisition.boost.density_filter must be a boolean")
        if d.get("background") not in (None, "quadratic"):
            raise ValueError("acquisition.boost.background must be 'quadratic' or absent")
        if d.get("background_fit", "crude") not in ("crude", "least_squares"):
            raise ValueError("acquisition.boost.background_fit must be 'crude' or 'least_squares'")
        if d.get("background_fit", "crude") != "crude" and d.get("background") != "quadratic":
            raise ValueError("acquisition.boost.background_fit needs acquisition.boost.background: quadratic")
        if "background_window" in d:
            w = d["background_window"]
            if isinstance(w, (bool, str)) or w is None or not float(w) > 0:
                raise ValueError("acquisition.boost.background_window must be a positive number")
            if d.get("background_fit", "crude") != "least_squares":
                raise ValueError("acquisition.boost.background_window needs acquisition.boost.background_fit: least_squares")
        if d.get("region") is not None and (isinstance(d["region"], bool) or not float(d["region"]) > 1):
            raise ValueError("acquisition.boost.region must be a number above 1 or absent")
        q = d.get("region_quantile")
        if q is not None and (isinstance(q, bool) or not 0 < float(q) <= 1):
            raise ValueError("acquisition.boost.region_quantile must be a number in (0, 1] or absent")
        edge = d.get("train_domain")
        if edge is not None and (isinstance(edge, bool) or not float(edge) >= 1):
            raise ValueError("acquisition.boost.train_domain must be a number of at least 1 or absent")
        if (q is not None or edge is not None) and d.get("region") is None:
            # Without the region every chain and search sees the network over the whole box,
            # where a network trained on part of it has nothing to hold it down.
            raise ValueError("acquisition.boost.region_quantile and train_domain need acquisition.boost.region")
        if d.get("mixing") is not None and (isinstance(d["mixing"], bool) or not 0 < float(d["mixing"]) < 1):
            raise ValueError("acquisition.boost.mixing must be a number between 0 and 1 or absent")
        depth = d.get("mode_depth")
        if depth is not None and depth != "auto" and (isinstance(depth, (bool, str)) or not float(depth) > 0):
            raise ValueError("acquisition.boost.mode_depth must be a positive number, auto, or absent")
        floor = d.get("balance_floor")
        if floor is not None and (isinstance(floor, (bool, str)) or not 0 < float(floor) <= 1):
            raise ValueError("acquisition.boost.balance_floor must be a number in (0, 1] or absent")
        if d.get("bridge_split", "walkers") not in ("walkers", "ensembles"):
            raise ValueError("acquisition.boost.bridge_split must be 'walkers' or 'ensembles'")
        if d.get("bridge_ensembles") is not None:
            if isinstance(d["bridge_ensembles"], bool) or d["bridge_ensembles"] not in (2, 4):
                raise ValueError("acquisition.boost.bridge_ensembles must be 2, 4 or absent")
            if d.get("bridge_split", "walkers") != "ensembles":
                raise ValueError("acquisition.boost.bridge_ensembles needs acquisition.boost.bridge_split: ensembles")
        if d.get("boosts") is not None and (isinstance(d["boosts"], bool) or int(d["boosts"]) < 1):
            raise ValueError("acquisition.boost.boosts must be an integer of at least 1 or absent")
        special = {"background": lambda v: v, "background_fit": lambda v: v, "region": lambda v: None if v is None else float(v),
                   "region_quantile": lambda v: None if v is None else float(v),
                   "train_domain": lambda v: None if v is None else float(v),
                   "mode_depth": lambda v: None if v is None else v if v == "auto" else float(v),
                   "mixing": lambda v: None if v is None else float(v),
                   "balance_floor": lambda v: None if v is None else float(v),
                   "bridge_split": lambda v: v, "bridge_ensembles": lambda v: None if v is None else int(v),
                   "sampler": lambda v: v, "climb": lambda v: v,
                   "hmc_fallback_leapfrog": lambda v: None if v is None else float(v),
                   "boosts": lambda v: None if v is None else int(v)}
        out = cls(**{k: (special[k](v) if k in special else bool(v) if kinds[k] in (bool, "bool") else
                        float(v) if kinds[k] in (float, "float") else int(v)) for k, v in d.items()})
        if (out.n < 1 or out.start_iteration < 0 or out.barrier <= 0 or not 0 <= out.min_share < 1
                or out.walkers < 4 or out.walkers % 2 or out.cool_steps < 1 or out.steps < 100
                or out.components < 1 or out.pool_factor < 1 or out.candidate_barrier <= 0):
            raise ValueError(
                "acquisition.boost: n, cool_steps, components, pool_factor >= 1; start_iteration >= 0; "
                "barrier, candidate_barrier > 0; 0 <= min_share < 1; walkers even and >= 4; steps >= 100")
        return out


@dataclass(frozen=True)
class OuterBlockConfig:
    """acquisition.fast_slow.outer: a block of parameters slower than the slow ones, which a cluster of clusters
    shares (dataset/fast_slow.py, docs/fast_slow.md, "A block slower still"). Each point the density filter chooses
    becomes `k` cosmologies with its outer coordinates, the other coordinates from the network's tempered
    distribution there, and each cosmology the first of a cluster of fast_slow.k. Made for a likelihood whose most
    expensive stage depends on a few of the slow parameters only and keeps its last result: a reheating
    temperature, whose neutrino stage CLASS++ solves once for all cosmologies at that temperature."""

    slow: tuple  # the outer parameters by name; each must be one of fast_slow's slow parameters
    k: int       # cosmologies per value of the outer parameters in a tempered batch, the filter's point included
    # The same in a boost and in the design, or None: the boosts' (the design's) clusters are fast_slow's only.
    # Each needs fast_slow's own boost_k (design_k).
    boost_k: int | None = None
    design_k: int | None = None
    # For the log only: what a cosmology at known outer coordinates costs, in units of a full evaluation.
    cost_ratio: float | None = None

    @classmethod
    def from_dict(cls, d):
        _validate_mapping(cls, d)
        slow = d.get("slow")
        if (not isinstance(slow, (list, tuple)) or not slow
                or not all(isinstance(name, str) for name in slow)):
            raise ValueError("acquisition.fast_slow.outer.slow must be a non-empty list of parameter names")
        if len(set(slow)) != len(slow):
            raise ValueError("acquisition.fast_slow.outer.slow names a parameter twice")
        sizes = {}
        for key in ("k", "boost_k", "design_k"):
            value = d.get(key)
            if key == "k" and value is None:
                raise ValueError("acquisition.fast_slow.outer needs k, the number of cosmologies per cluster")
            if value is not None and (isinstance(value, (bool, str)) or int(value) != value or int(value) < 2):
                raise ValueError(f"acquisition.fast_slow.outer.{key} must be an integer of at least 2"
                                 + ("" if key == "k" else " or absent"))
            sizes[key] = None if value is None else int(value)
        ratio = d.get("cost_ratio")
        if ratio is not None and not 0 <= float(ratio) <= 1:
            raise ValueError("acquisition.fast_slow.outer.cost_ratio must be between zero and one or absent")
        return cls(slow=tuple(slow), cost_ratio=None if ratio is None else float(ratio), **sizes)


@dataclass(frozen=True)
class FastSlowConfig:
    """acquisition.fast_slow: a tempered batch as clusters of `k` points that share their slow coordinates
    (dataset/fast_slow.py, docs/fast_slow.md). The density filter chooses `n_append` points as before; each then
    gets k - 1 further members with its slow coordinates and fast coordinates from the network's tempered
    distribution there, so the batch holds n_append * k points and costs n_append * (1 + (k - 1) rho) full
    evaluations when a true evaluation that repeats the cosmology costs rho of a full one. Absent (the default):
    no clusters, and the loop is exactly as it was. A boost is clustered only with `boost_k`, the design only
    with `design_k`."""

    k: int  # points per cluster, the filter's point included
    # The slow parameters by name, or "auto": the sampled parameters that reach a theory code, from Cobaya's own
    # record of what each component depends on (likelihood wrapper cobaya only).
    slow: tuple | str = "auto"
    steps: int = 150  # chain steps on the network between two members of a cluster
    # For the log and the metrics only: what a member costs in units of a full evaluation. The loop does not
    # measure it (analysis of a run's call journal does) and nothing is decided by it.
    cost_ratio: float | None = None
    # Points per cluster in a boost, or None (the default): the boosts are not clustered. With it, the
    # acquisition.boost.n points of a boost are n / boost_k posterior points, each with boost_k - 1 further
    # members from the network's posterior at its slow coordinates: the same number of training points for
    # n / boost_k * (1 + (boost_k - 1) rho) full evaluations.
    boost_k: int | None = None
    # Points per cluster in the initial design, or None (the default): the design is not clustered. With it, the
    # prior.n_samples points keep their own fast coordinates, and each group of design_k takes its slow ones from
    # a second design of n_samples / design_k points of the same kind: a Latin hypercube stays one in the fast
    # coordinates (n_samples strata) and in the slow ones (n_samples / design_k strata, design_k points in each).
    # prior.n_samples must be a multiple of it.
    design_k: int | None = None
    # Optional `outer:` mapping (OuterBlockConfig): clusters of clusters that share a block slower still.
    outer: OuterBlockConfig | None = None

    @property
    def group(self):
        """Consecutive points of a tempered batch that one rank evaluates: a cluster, or a cluster of clusters."""
        return self.k * (1 if self.outer is None else self.outer.k)

    @property
    def boost_group(self):
        """The same in a boost: 1 when the boosts are not clustered."""
        if self.boost_k is None:
            return 1
        return self.boost_k * (1 if self.outer is None or self.outer.boost_k is None else self.outer.boost_k)

    @property
    def design_group(self):
        """The same in the design: 1 when the design is not clustered."""
        if self.design_k is None:
            return 1
        return self.design_k * (1 if self.outer is None or self.outer.design_k is None else self.outer.design_k)

    @classmethod
    def from_dict(cls, d):
        _validate_mapping(cls, d)
        outer = None
        if d.get("outer") is not None:
            outer = OuterBlockConfig.from_dict(d["outer"])
            for key in ("boost_k", "design_k"):
                if getattr(outer, key) is not None and d.get(key) is None:
                    raise ValueError(f"acquisition.fast_slow.outer.{key} needs acquisition.fast_slow.{key}: "
                                     "the clusters of a cluster of clusters")
            slow = d.get("slow", "auto")
            if not isinstance(slow, str) and isinstance(slow, (list, tuple)):
                missing = [name for name in outer.slow if name not in slow]
                if missing:
                    raise ValueError(f"acquisition.fast_slow.outer.slow names parameters that are not slow: {missing}")
                if set(outer.slow) == set(slow):
                    raise ValueError("acquisition.fast_slow.outer.slow holds every slow parameter: a cosmology "
                                     "would be its own cluster of clusters")
        elif "outer" in d:
            raise ValueError("acquisition.fast_slow.outer needs slow and k")
        sizes = {}
        for key in ("boost_k", "design_k"):
            value = d.get(key)
            if value is not None and (isinstance(value, (bool, str)) or int(value) != value or int(value) < 2):
                raise ValueError(f"acquisition.fast_slow.{key} must be an integer of at least 2 or absent")
            sizes[key] = None if value is None else int(value)
        if "k" not in d:
            raise ValueError("acquisition.fast_slow needs k, the number of points per cluster")
        if int(d["k"]) < 2:
            raise ValueError("acquisition.fast_slow.k must be an integer of at least 2")
        slow = d.get("slow", "auto")
        if isinstance(slow, str):
            if slow != "auto":
                raise ValueError("acquisition.fast_slow.slow must be a list of parameter names or auto")
        elif (not isinstance(slow, (list, tuple)) or not slow
              or not all(isinstance(name, str) for name in slow)):
            raise ValueError("acquisition.fast_slow.slow must be a non-empty list of parameter names or auto")
        ratio = d.get("cost_ratio")
        if ratio is not None and not 0 <= float(ratio) <= 1:
            raise ValueError("acquisition.fast_slow.cost_ratio must be between zero and one or absent")
        return cls(k=int(d["k"]), slow=slow if isinstance(slow, str) else tuple(slow),
                   steps=int(d.get("steps", 150)), cost_ratio=None if ratio is None else float(ratio),
                   outer=outer, **sizes)


@dataclass(frozen=True)
class IdlePointsConfig:
    """acquisition.idle_points: extras for the ranks that wait while rank 0 trains, samples and draws the next batch
    (utils/idle_points.py, docs/idle_points.md). Beside every batch more points are drawn from the same network; the
    ranks off rank 0's socket evaluate them whenever they wait for rank 0, and at the next batch those evaluated take
    the place of as many of its own points: every batch holds the points it would hold without the setting, at most
    `share` of them drawn by the network before. Absent (the default): no extras are drawn and the loop is exactly as
    it was.

    In the boosts only (Steen, 19 December 2026): no extras are drawn beside a tempered batch, where the posterior
    still moves and the hand-over criterion must be taken at the network's own picks; it needs acquisition.boost."""

    # The most of a boost's n the extras of the gap before it may take the place of, and so the extras drawn beside
    # every boost: those not evaluated by the next boost are dropped.
    share: float = 1.0
    # The boosts at the start of the boost phase beside which no extras are drawn. The first boost never takes extras
    # (nothing is drawn beside a tempered batch); with `after` k the first that does is boost k + 2.
    after: int = 0
    # Where the extras are not evaluated. "socket": on any rank of rank 0's socket, which takes ranks bound to
    # sockets (mpirun --map-by core --bind-to socket; utils/idle_points.setup stops the run otherwise). An integer:
    # the first this many ranks of rank 0's node, rank 0 included. "auto": as many as TensorFlow's threads
    # (TF_NUM_INTRAOP_THREADS, 8 where it is not set).
    keep_cores: int | str = "socket"

    @classmethod
    def from_dict(cls, d):
        _validate_mapping(cls, d)
        share = d.get("share", 1.0)
        if isinstance(share, (bool, str)) or not 0 < float(share) <= 1:
            raise ValueError("acquisition.idle_points.share must be a number above 0 and at most 1")
        keep = d.get("keep_cores", "socket")
        if isinstance(keep, str):
            if keep not in ("socket", "auto"):
                raise ValueError("acquisition.idle_points.keep_cores must be socket, auto or an integer of at least 1")
        elif isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
            raise ValueError("acquisition.idle_points.keep_cores must be socket, auto or an integer of at least 1")
        after = d.get("after", 0)
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise ValueError("acquisition.idle_points.after must be an integer of at least 0")
        return cls(share=float(share), keep_cores=keep, after=after)


@dataclass(frozen=True)
class AcquisitionConfig:
    n_append: int
    n_neighbors: int
    target_temperature: float
    pool_factor: int

    # Points re-drawn from the quadratic fit EVERY iteration, using the whole
    # accumulated training set rather than the initial design alone. 0 (the default)
    # leaves the loop exactly as it was. Distinct from prior.n_inject, which injects once
    # after the initial design: this one tracks the fit as it improves, and costs
    # n_inject evaluations per iteration rather than once.
    n_inject: int = 0

    # n_append_step: the tempered batch grows by this many points per network: the batch that follows network i
    # holds n_append + i * n_append_step points (clusters, with acquisition.fast_slow). 0 (the default): every batch
    # holds n_append. WHY: a warm-started training whose new points are a small share of its set finds its lowest
    # validation loss in its first epochs and keeps them (12 Dec 2026: 51% of the trainings at 2-5% new points, 11%
    # at 30-50%, none of those whose set more than doubled); with constant batches the share falls as 1 / (i + 1),
    # with a step of n_append as 2 / (i + 2). Fewer trainings and audits for the same points as well. Arithmetic,
    # not geometric. The audit's budget stays a fraction of n_append; the boosts have their own size (boost.n).
    n_append_step: int = 0

    # Optional `acquisition.audit:` mapping (an empty mapping takes every default).
    audit: AuditConfig | None = None

    # Optional `acquisition.boost:` mapping (n and start_iteration are required).
    boost: BoostConfig | None = None

    # Optional `acquisition.fast_slow:` mapping (k is required).
    fast_slow: FastSlowConfig | None = None

    # Optional `acquisition.idle_points:` mapping (an empty mapping takes every default).
    idle_points: IdlePointsConfig | None = None

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        if d.get("fast_slow") in (None, True) and "fast_slow" in d:
            raise ValueError("acquisition.fast_slow needs k, the number of points per cluster")
        return cls(
            n_append=int(d["n_append"]),
            n_neighbors=int(d["n_neighbors"]),
            target_temperature=float(d["target_temperature"]),
            n_inject=int(d.get("n_inject", 0)),
            n_append_step=cls._step(d.get("n_append_step", 0)),
            pool_factor=int(d["pool_factor"]),
            audit=cls._section(AuditConfig, d, "audit"),
            boost=cls._section(BoostConfig, d, "boost"),
            fast_slow=cls._section(FastSlowConfig, d, "fast_slow"),
            idle_points=cls._section(IdlePointsConfig, d, "idle_points"),
        )

    @staticmethod
    def _step(value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"acquisition.n_append_step must be a whole number of points, 0 or more, not {value!r}")
        return value

    def batch(self, iteration):
        """The size of the tempered batch that follows network `iteration` (n_append_step)."""
        return self.n_append + self.n_append_step * int(iteration)

    @staticmethod
    def _section(section, d, name):
        """An opt-in section: absent or false is off; null, true or {} is every default.
        (`audit: false` used to switch the audit on with its defaults.)"""
        value = d.get(name, False)
        if value is False:
            return None
        return section.from_dict({} if value is None or value is True else value)


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int
    n_neurons: int
    activation: str

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        return cls(
            n_layers=int(d["n_layers"]),
            n_neurons=int(d["n_neurons"]),
            activation=str(d["activation"]),
        )


# The training settings a member of training.members may have of its own (member_settings).
MEMBER_SETTING_KEYS = ("lr_hold", "lr_patience", "lr_factor", "input_scale", "random_start_weights",
                       "weight_decay", "start")
INPUT_SCALES = ("rows", "all", "prior")


def _member_settings(raw, members, pilot, lr_schedule, warm_start):
    """training.member_settings validated: a tuple of dicts (MEMBER_SETTING_KEYS), or None."""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("training.member_settings must be a non-empty list of mappings ({} is the run's own "
                         "settings)")
    if members < 2:
        raise ValueError("training.member_settings needs training.members of at least 2")
    if not pilot:
        raise ValueError("training.member_settings needs training.member_pilot: members with different settings "
                         "are chosen by true evaluations, not by a loss")
    out = []
    for i, entry in enumerate(raw):
        where = f"training.member_settings[{i}]"
        if entry is None:
            entry = {}
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        unknown = sorted(set(entry) - set(MEMBER_SETTING_KEYS))
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown}; allowed: {', '.join(MEMBER_SETTING_KEYS)}")
        clean = {}
        for key, value in entry.items():
            if value is None or isinstance(value, bool):
                raise ValueError(f"{where}.{key} must be set (not null or a boolean)")
            if key in ("lr_hold", "lr_patience"):
                if not isinstance(value, int) or value < (0 if key == "lr_hold" else 1):
                    raise ValueError(f"{where}.{key} must be an integer of at least {0 if key == 'lr_hold' else 1}")
                clean[key] = int(value)
            elif key == "lr_factor":
                if not 0.0 < float(value) < 1.0:
                    raise ValueError(f"{where}.lr_factor must be between zero and one")
                clean[key] = float(value)
            elif key == "weight_decay":
                if not float(value) >= 0.0:
                    raise ValueError(f"{where}.weight_decay must be at least 0")
                clean[key] = float(value)
            elif key == "input_scale":
                if value not in INPUT_SCALES:
                    raise ValueError(f"{where}.input_scale must be one of {', '.join(INPUT_SCALES)}")
                clean[key] = str(value)
            elif key == "random_start_weights":
                if value not in ("best", "last"):
                    raise ValueError(f"{where}.random_start_weights must be best or last")
                clean[key] = str(value)
            elif key == "start":
                if value not in ("cold", "warm"):
                    raise ValueError(f"{where}.start must be cold or warm")
                clean[key] = str(value)
        if clean.get("lr_hold") and lr_schedule != "plateau":
            raise ValueError(f"{where}.lr_hold needs lr_schedule: plateau")
        if clean.get("start") == "warm":
            if not warm_start:
                raise ValueError(f"{where}.start: warm needs training.warm_start")
            if "random_start_weights" in clean:
                raise ValueError(f"{where}: a warm-started member keeps its last weights; random_start_weights "
                                 "is for members from random weights")
        out.append(clean)
    return tuple(out)


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float
    loss: str
    sigma_level: float
    n_epochs: int
    batch_size: int
    validation_split: float
    patience: int
    # Floor on the msre effective sample size, as a fraction of the training set. The
    # default is ON: without it the loss collapses onto one or two points whenever the
    # initial design misses the peak by much, which on a 29D target scored 260x the
    # credible metric's noise floor against 8x with the floor active. It anneals itself
    # away once the training set fills in, so it costs nothing where it is not needed.
    # Set 0.0 to recover the untouched loss exactly.
    msre_ess_floor: float = 0.1

    # Learning-rate annealing. 'plateau' reduces the rate by lr_factor
    # whenever val_loss stalls for lr_patience epochs, down to lr_min, and then stops
    # lr_grace epochs later. 'none' restores the previous fixed-rate behaviour with the
    # plain `patience` EarlyStopping.
    #
    # Absent from a YAML the key is 'none' (the field's default below, and from_dict's);
    # some historical comparison YAMLs set 'plateau'. It is an opt-in experiment,
    # not a generally recommended setting: sparse 58D designs later showed worse
    # posterior accuracy. The following measured gain applies to the dense 31D
    # ridge experiment only, at a matched epoch budget against a fixed 1e-4:
    #
    #     validation loss   2.1x lower      credible metric   2.4x better
    #     median dCM        0.0135 vs 0.0322 (both seeds beat both fixed seeds)
    #     better on 27 of 31 parameters, 6 resolvable wins, 0 resolvable losses
    #
    # The mechanism is in the loss curve. At a fixed rate the coefficient of variation
    # over the 250 epochs before the best epoch is 124% and only 2 of those epochs come
    # within 10% of the best -- the optimiser is sampling a wide noise ball and
    # restore_best_weights catches a lucky dip. Annealed: CV 24%, and 97 epochs within
    # 10%. The weights are a settled minimum rather than a fortunate draw, which also
    # removes an uncontrolled source of run-to-run variance.
    #
    # `patience` is UNUSED when lr_schedule is 'plateau' -- see
    # training/training.py::StopAfterScheduleExhausted for why a plain patience cannot
    # terminate an annealed run at all.
    #
    # ON THE VALUE OF lr_patience. A 2x2 factorial over lr_patience 25/50 and lr_min
    # 1e-6/1e-7 (seed 42; the second seed was not run) found:
    #
    #     lr_patience  lr_min   epochs  min_lr at   val_loss
    #              50    1e-6      472        372   7.47e-05
    #              25    1e-6      305        205   1.95e-03   <- 26x WORSE
    #              50    1e-7      573        473   7.31e-05      (+2% for +101 epochs)
    #              25    1e-7      356        256   1.99e-03   <- 26x WORSE
    #
    # lr_patience 25 is catastrophic: it anneals so fast that the rate is frozen at the
    # floor by epoch 205, before the optimiser has descended, and the 305 epochs are cheap
    # only because the run is dead. The failure mode is therefore annealing TOO EARLY, and
    # 75 is set here to move further from it. lr_min 1e-7 was rejected: 2% of loss for 21%
    # more epochs, and a 2x loss spread in this family moved the credible metric by 9%,
    # far below its 0.025 floor.
    #
    # 75 IS AN EXTRAPOLATION, NOT A MEASUREMENT. The factorial establishes 25 << 50; it
    # does not establish 75 > 50. It is the cautious side of a known failure direction.
    # If it is ever measured, record the result here.
    # DEFAULT REVERTED TO 'none' ON 16 SEPTEMBER 2026 -- constant learning rate.
    #
    # Annealing remains available and is still 2.1x better on validation loss at a
    # matched budget on a DENSE training set (the section 6.2 result, measured on
    # data_it_15.csv with 32,100 points). But it is unsafe on a SPARSE one, and the
    # initial design of any high-dimensional run is sparse by construction.
    #
    # Measured on 58D iteration 0 (2,100 points, c inflated 1008x), three seeds each:
    #
    #     fixed 1e-4   1.4977e-02   1.8308e-02   1.4500e-02     spread 1.26x
    #     annealed     3.2887e-02   1.3641e-01   3.8296e-02     spread 4.15x
    #
    # The two sets do not overlap: the worst fixed run beats the best annealed run by
    # 1.80x, complete separation at one-sided p = 0.05. Annealing is also four times
    # less predictable, and its worst seed landed 9.1x above the fixed-rate result with
    # its first reduction at epoch 86.
    #
    # WHY. On sparse data val_loss is a wide noise ball -- at 58D iteration 0 it swings
    # a factor of two between neighbouring epochs (3.29e-02 at 520, 6.28e-02 at 580).
    # The plateau detector reads that as convergence and reduces the rate, after which
    # improvement is slower still, so the next plateau fires sooner and the rate
    # collapses. The best epoch is then a lucky dip caught by restore_best_weights
    # rather than a settled minimum.
    #
    # THE CONSEQUENCE IS NOT LOCAL. A 2.2x worse iteration-0 emulator produced an
    # acquisition that DISPERSED instead of contracting (selected-point spread 1.32
    # against the baseline's 0.18), which produced a reproducible iteration-1 training
    # failure, which contaminated every later training set. By iteration 10 the 58D
    # posterior sat entirely outside the truth's 95% contour in every cosmological
    # parameter, with 24 of 58 parameters above dCM 3.5 against the fixed-rate arm's 7.
    # An offline replay cleared the walker count, thinning, chain length and the batched
    # selector; swapping only the iteration-0 emulator moved the spread 1.203 -> 0.108.
    #
    # Set 'plateau' deliberately, on a target whose initial design is known to be dense.
    lr_schedule: str = "none"
    lr_factor: float = 0.3
    lr_patience: int = 75
    lr_min: float = 1e-6
    lr_grace: int = 100

    # Warm-starting: initialise iteration N's network from iteration N-1's trained
    # weights instead of at random. Enabled by default. The measurements below were made
    # before the scaler compensation (25 September 2026) was added.
    #
    # The scalers are NOT inherited. build_model adapts an input Normalization to the
    # current inputs and builds a TargetDenormalization from the current targets; both
    # are data statistics that move as the training set grows. Only the 22 trainable
    # weight tensors were transferred, so predictions changed when the scalers
    # changed. model.network.transfer_warm_start now compensates for that. Carrying the
    # scalers over instead ("warm-continue") was measured and is NOT better: it starts
    # far closer (initial val_loss 4.97e-04 against cold's converged 3.96e-04 at 31D
    # iteration 10) but finishes no better, and it accumulates stale statistics.
    #
    # MEASURED on the 31D ridge, cold against warm-transfer, same data and split:
    #
    #     iteration   epochs to reach cold's best val_loss      epochs run
    #            1    164 vs 1022  (6.2x fewer)                 538 vs 1027
    #            5    251 vs 1038  (4.1x fewer)                 425 vs 1044
    #           10      2 vs  722  (warm beat cold's FINAL      402 vs  722
    #                               result in two epochs)
    #
    # Credible metric at iteration 10: median 0.0187 against cold's 0.0198 (a null --
    # both sit at the ~0.018 measurement floor), max excluding x_30 0.0431 against
    # 0.1066. So: equal-or-better accuracy for roughly half the epochs. At iteration 1
    # the dCM comparison was mixed and every arm was far from converged, so the safe
    # claim is "as accurate, much cheaper", not "more accurate".
    #
    # It also reduces exposure to a schedule that anneals too early, because a warm
    # network does not need the long from-scratch descent in the first place.
    #
    # DEFAULT TURNED ON 17 SEPTEMBER 2026, on two full runs each matched to its own
    # baseline on every setting except this one:
    #
    #     target            epochs run           it15 median dCM      it15 max
    #     58D CLOE +/-10s   7,852 vs 23,187      0.2318 vs 0.2551     0.6523 vs 1.0598
    #     31D ridge         8,539 vs 21,724      0.0081 vs 0.0209     0.0565 vs 0.0754
    #
    # i.e. 2.95x and 2.54x fewer epochs at equal or better accuracy. On 58D iteration 10
    # the worst parameter came in at 1.1704 against the baseline's 9.4522, with zero of
    # 58 parameters above dCM 3.5 where the baseline had seven -- roughly the baseline's
    # ITERATION-15 quality reached at iteration 10.
    #
    # Iteration 0 cannot be warm started, which makes it a free control: with nothing to
    # inherit it must reproduce the baseline exactly, and it did on both runs to four
    # digits (58D 2071 epochs at 1.4977e-02; 31D 1697 at 6.8004e-04). That is what
    # confirms warm_start was the only active variable in each comparison.
    #
    # THE OBJECTION DID NOT MATERIALISE. c re-solves every iteration, so inherited
    # weights are optimal for a different loss; the feared signature was val_loss
    # degrading as the weights age. It improved instead. TargetDenormalization is
    # rebuilt from the current target distribution each iteration, so the output is
    # rescaled before a single gradient step; what the weights carry is the SHAPE of the
    # function, which changes slowly.
    #
    # KNOWN BLEMISH: the 31D run is not monotone -- its iteration-10 median (0.0565) is
    # worse than both its own iteration 5 and the baseline's iteration 10, though both
    # sit near the ~0.018-0.026 measurement floor and its maxima are better at both
    # iterations. One seed per run. Set warm_start: false to restore cold starts.
    warm_start: bool = True
    # random_start_weights: which weights a training of the boost phase that starts from random
    # weights keeps (warm_start: false, the first training after the background is fitted, and the
    # members from random weights of training.members): last (the default since 23 December 2026)
    # the weights at the end of the schedule, as a warm-started training of the boost phase always
    # does; best the epoch of the lowest validation loss, the behaviour before. The ordinary loop
    # is unchanged.
    #
    # WHY. The lowest validation loss is a poor guide to the error at the posterior. The first
    # training of the boosts has the design points in its set, and its validation loss is then the
    # misfit of the held-out design points, flat and noisy from about epoch 100 on while the fit
    # near the posterior is still improving. Replayed on the training sets of four real runs (44 to
    # 49 parameters, two seeds each, 23 December 2026), every one of the eight trainings kept an
    # epoch between 111 and 333 of 511 to 693, with 2.0 to 2.8 times the error at the runs' true
    # values of the same training's last weights; the last weights reproduced the runs' own
    # networks, which had kept their last or a late epoch. Of the 55 first boost trainings of runs
    # since 12 December, 19 kept an epoch more than 50 before the end. The next warm-started
    # training repairs an early epoch to within 10%, so the error of the last network is the same
    # and what is gained is the first boost network, the one the second boost is drawn from. In
    # the replays of eight other real runs (15 to 82 parameters) the lowest validation loss fell
    # at or near the last epoch, and the choice changes nothing there. Earlier: networks 18, 24 and
    # 35 of a Euclid network-truth run trained again from random weights (two seeds each, 18
    # November): two of the six kept an early epoch (159 and 79) with twice the error; with the
    # last weights all six were within 3-10% of the warm-started run.
    # The one case measured the other way: on network 7 of an analytic egg-box run with an
    # unresolved comb (19 November) the best epochs (101, 131 of about 470) fitted the Gaussian
    # directions to 0.29 and 0.31 and the last weights to 0.38 and 0.53 (the warm-started network
    # 2.11): there the early epoch had not yet fitted the comb as noise (docs/boost.md, "Weights
    # kept by a training from random weights"). A member can keep best by training.member_settings.
    random_start_weights: str = "last"
    # weight_decay: decoupled weight decay (AdamW, training/training.py build_optimizer) of the
    # Dense kernels in the boost phase's warm-started trainings: rank 0's from network N - 1, and a
    # member with start: warm; 0 is Adam. A training from random weights is not decayed (the first
    # training after the boosts' start, where the background is fitted, and the members from random
    # weights), nor are the ordinary loop and the audit's fine-tunes. A member's own weight_decay in
    # member_settings is its own (a start: warm member trained from random weights has none).
    #
    # WHY the default 0.01 (Steen, 1 December 2026). The warm-started chain's kernels grow with
    # every training, and decay caps that. Replays of eight analytic and network-truth runs' boosts
    # (29 November) gave 0.61-1.01 of the undecayed chain at 0.01, whereas 0.03 and 0.1 helped some
    # likelihoods and harmed others. On real likelihoods (1 December 2026, branches of the CLOE 44D
    # LambdaCDM and LambdaCDM + m_nu runs and the 49-parameter Planck run, one training per network,
    # as the runs had) the error at each boost's own points was 0.87-0.97 of the undecayed control's
    # at equal true evaluations over 10-17 networks (0.91, 0.92-0.96 and 0.89-0.92 at the last),
    # at the same time per iteration, with no loss growing over the run; members with settings of
    # their own gave about the same at 1.3-1.7 times the time. The one loss measured is a
    # 16-parameter analytic twin with sharp kinks (1.15 and growing with 0.01 from early in the
    # boosts). Warm trainings only: decay from random weights stopped every training from finding a
    # comb at 0.1, and the CLOE LambdaCDM branch's first boost network, decayed from random weights,
    # had 11 times the control's error before the warm chain recovered. weight_decay: 0 gives the
    # earlier behaviour.
    weight_decay: float = 0.01
    # The first training that includes points added by `client.py augment`
    # (dataset/augment.py, docs/augment_training.md) runs with lr_patience, lr_grace and
    # patience multiplied by this factor. Every later iteration uses the ordinary schedule
    # again. 1 switches it off. It has no effect in a run that is never augmented.
    #
    # WHY. Warm starting works because the training set changes little from one iteration
    # to the next, so the inherited network is already close. An injection of profile points
    # is not such a change: on SINU (Planck + DESI DR2) it raised the best known value by 24
    # log-units and opened a region the network had rated 123 log-units too low. The
    # ordinary schedule then declares a plateau long before the new region is fitted.
    #
    # MEASURED on that run, iteration 11
    # retrained on the same 25,496 points, warm start, c = 19.2, only the schedule changed:
    #
    #     factor   epochs   misfit of the summit's   error on the true    strong mode's
    #                       own training points      profile ridge (rms)  posterior weight
    #          1      405   +5.7 log-units           6.7 log-units         1.6% (it10 network)
    #          3     2513   +0.9                     3.0                  18.4%
    #
    # With the short schedule the network has the strong-coupling minimum 3.0 in chi^2 above
    # the weak one (the true profile has them level), which is what pushed the mode out to
    # the 99% contour. Lowering c instead (19.2 -> 3.4) also fits the summit but erodes the
    # barrier in the network's own profile from 12.9 to 4.2 (truth 13.4). A cold start fits
    # best of all (0.4 log-units on the ridge) but grew a runaway optimum 0.5 box widths from
    # any data that the acquisition chain then goes to with every sample.
    #
    # 3 IS THE ONLY VALUE MEASURED, and it was measured five iterations after the injection,
    # not on the injection's own first training, where this option applies it. It costs that
    # one training about six times its usual epochs (64 minutes against 7 here).
    augment_schedule_factor: float = 3.0

    # Several trainings of each network, the best kept (training/members.py, docs/members.md).
    # A feature of the boosts: it acts from the first training on boost points (the network after
    # the boosts' start) on, and every network of the tempered phase is trained once; it needs
    # acquisition.boost (a run without one is refused).
    # members: K > 1 trains every such network K times on the same training set with the same
    # settings: rank 0 as before (warm-started when warm_start is on) and K - 1 times from
    # random weights, each with its own seed, on ranks that would otherwise wait for the next
    # evaluation (the members left over when the run has fewer ranks are trained on rank 0 after
    # its own). selection_share of the points acquired since the previous training is held out
    # from all of them and decides: the warm network is kept unless a member from random weights
    # has a selection loss lower by more than member_margin (a fraction), otherwise the lowest
    # is kept. member_threads: TensorFlow threads of a member (default TF_NUM_INTRAOP_THREADS, else 4).
    #
    # WHY. A training ends either resolving the fine structure of the likelihood or on a
    # plateau where it is smoothed out, and which one depends on the start: on the saved
    # training sets of networks 13 and 14 of an axion monodromy run, one in three and two in
    # three random starts resolved it (error 0.6-1.0 at posterior points they had not seen,
    # against 3.9-4.0 for the others); a longer or more patient schedule did not
    # (docs/members.md). A warm start keeps the state it inherits.
    # members: 1 (the default) holds out nothing and asks no rank: the run is as before.
    members: int = 1
    selection_share: float = 0.1
    member_margin: float = 0.2
    member_threads: int | None = None
    # Where the members train (utils/devices.py, docs/members.md "On GPUs"): auto, a GPU when the
    # member's process sees one (each member rank takes one GPU of its node, with memory growth, so
    # that they share them) and else the CPU; cpu; gpu, which stops a member that sees no GPU.
    # Rank 0 uses a GPU whenever it sees one, whatever this says.
    member_device: str = "auto"
    # The choice between the members by true evaluations (training/members.py, "the pilot";
    # docs/members.md). member_pilot: n > 0 has every member draw n points of its own posterior
    # (T = 1, inside the network's region; member_pilot_steps steps of member_pilot_walkers walkers, at least 2 ndim),
    # evaluates the pool once with the true likelihood (it joins the training set) and keeps the
    # member with the smallest error (member_pilot_score, below) over the pool's points that the truth or that member puts
    # within member_pilot_depth of the best (default: the msre scale 0.5 chi^2(sigma_level, ndim));
    # nothing is held out then. 0: the held-out selection set chooses (above).
    #
    # WHY. The selection loss misses false plateaus: on network 8 of branches of two axion
    # monodromy runs with members: 12, the member it kept was 35.6 and 3.2 too high on average at
    # the points of its own pilot chain, while the pilot's choice was within 0.2; the kept network's
    # boost then had a scatter of 4.0 against 2.1-2.2 for any cold member at the same points
    # (docs/members.md).
    member_pilot: int = 0
    member_pilot_steps: int = 20000
    member_pilot_walkers: int = 256
    member_pilot_depth: float | None = None
    # member_pilot_score: corrected (the default) judges each member by its rms error with its own
    # constant offset removed (the median of its error where the truth is within the depth); rms is
    # the rms with the offset, the score before 19 November 2026. The points counted are the same.
    #
    # WHY. A constant does not change a posterior or a profile, only the evidence. On network 21 of
    # a 58-parameter Gaussian the warm network had the smallest scatter of six members at exact
    # posterior draws (0.080) and an offset of -0.19, and the rms (0.21 against 0.116) kept the
    # member with the largest scatter (0.115); corrected keeps the warm one (0.081 against 0.103).
    # On network 8 of the two axion branches with 12 members it keeps the members the rms kept
    # (offsets 0.1-0.5 against errors of 2-12; a false plateau stays at 12.4). The kept network's
    # offset is recorded (members_it_N.json, kept_offset) (docs/members.md).
    member_pilot_score: str = "corrected"
    # member_combine: auto (the default) is weighted where member_pilot is set and keep otherwise;
    # keep keeps one member as above; weighted adds the members'
    # average (training/members.py, docs/members.md "Averaging the members") to the pilot as one
    # more candidate: weighted by 1 / pilot error^2 over the members whose pilot error is at most
    # member_combine_within times the lowest, and scored at the pool's points as the members are.
    # Network N is the average only if its pilot error is lower than the kept member's by more than
    # member_combine_margin (a fraction); otherwise it is the kept member. The kept member is still
    # chosen and the next training starts from it, never from the average. Needs member_pilot. With
    # acquisition.audit the audit works on the kept member, and a network it fine-tunes is that member,
    # not the average; refused with member_combine_sampled: average, whose loop samples the average.
    #
    # WHY. At exact posterior draws of seven analytic runs with six members (27 November 2026,
    # docs/members.md): where the members are equally good (a 58-parameter Gaussian, errors
    # correlated by 0.3) the average had 0.68 of the kept member's scatter, about 2.2 times the
    # boost points. Where only some members have found a structure the plain average diluted it (a
    # comb's amplitude to 0.4-1.7 of 2.5, 6 to 86 times worse). The cut at `within` drops those
    # members and a member with a false maximum, but it does not protect a member that has learnt
    # more than the others: on 22 axion runs with 12 members (the next network's pilot pool as test
    # set) the warm member was 1.5-2 times better than the others late in the boosts, the pilot
    # errors understated that, and the average was worse than the kept member by more than 5% at
    # 32 of 185 networks (up to 1.56 times), the last networks included; gates on the spread of the
    # pilot errors did not prevent it. With the check at a margin of 0.1 no network of 445 (toy and
    # axion) was made worse by more than 3%; the average was used at all 42 Gaussian networks (0.68)
    # and at 55 of 185 axion networks (0.85); a margin of 0 let 8 worse axion networks through.
    #
    # WHY auto (Steen, 29 November 2026: the standard wherever the members' trainings are paid for).
    # On Grendel (docs/members.md "In a loop") the check refused the average until the axion
    # network-truth run had resolved its comb (networks 8-14), then used it at all networks but one
    # (15-32): 0.63-0.86 of the kept member's scatter at exact posterior draws, with
    # member_combine_sampled: kept at no extra time per iteration, and with the audit as well. In the two CLOE runs, where the warm
    # member stayed ahead of the members from random weights, it refused the average at every
    # network, so the networks were the kept members as with keep.
    member_combine: str = "auto"
    member_combine_within: float = 2.0
    member_combine_margin: float = 0.1
    # member_combine_sampled: which network the loop itself samples where network N is the average
    # (its tempered chain, the boost's mode search and draws, a continued run's acquisition): kept
    # (the default), the kept member, whose file is beside it, with the average only saved, as
    # model_it_N.keras, for everything that reads a run's networks afterwards; or average.
    #
    # WHY kept (Steen, 28 November 2026: the averaged run is too expensive). Sampling the average
    # evaluates every member it holds. On the axion network-truth run with 12 members (Grendel,
    # 27-28 November 2026; docs/members.md) an averaged iteration took 146 minutes against 78:
    # the tempered chain 24.4 minutes against 3.4, the boost's mixing test 40 against 4, its
    # draws 15 against 6; the training is the same. The control run's own members averaged after
    # the fact were nearly as good as the networks of the run that sampled its averages (0.176
    # against 0.173 at network 16, 0.149 against 0.135 at 17), so most of the gain is the average
    # itself, not the boosts drawn from it.
    member_combine_sampled: str = "kept"
    # member_settings: the members from random weights (1 .. K - 1) trained with settings of their
    # own, a list of mappings cycled over them (member k takes entry (k - 1) mod its length; {} is
    # the run's own settings), so that the pilot chooses between settings as well as seeds. Keys
    # (MEMBER_SETTING_KEYS): lr_hold (epochs the initial rate is held before the plateau rule may
    # lower it), lr_patience, lr_factor, input_scale (rows, the default: the rows trained on; all:
    # every row of the training set, the domain's outside included; prior: the prior box),
    # random_start_weights (best | last), weight_decay, and start: warm, a member warm-started from
    # network N - 1 as rank 0's (it keeps its last weights; trained from random weights where rank 0
    # is). Rank 0, the warm member, keeps the run's settings. None (the default): every member has
    # the run's settings, as before. Needs member_pilot: the choice between settings is by true
    # evaluations (losses are poor proxies of the error at the posterior).
    #
    # WHY (docs/members.md, "Members with different settings"; 29 November 2026). Several training
    # settings change the error at the posterior by factors of 2-6, and which is best depends on the
    # likelihood. CLiENT's pilot, simulated on 380 replayed networks of 14 network-truth data sets
    # at exact posterior draws, kept the best member of a set in nearly every set (rank correlation
    # with the true error 0.87-1.00). With the members [{}, {lr_hold: 226, lr_patience: 25},
    # {lr_hold: 226, lr_patience: 25, input_scale: prior}, {input_scale: all}] beside the warm one,
    # the network was 0.99-1.00 of today's on a 31D ridge, a 16D twin and a 22D axion truth, 0.88
    # on a 44D Euclid truth, 0.81 on a 10-peak comb at its threshold, and 0.05 on a 20-peak comb at
    # 108 000 boost points (resolved, where the run's own members resolved it only at 147 000),
    # with the slowest member at 1.03-1.18 times a default training. In branch runs of seven of those
    # runs (30 November 2026, 6 members, pilot 100) the list resolved a 15-peak comb six networks and
    # a 20-peak comb more than ten networks before the run's own settings, left the networks of
    # smooth likelihoods within 0.95-1.08 of today's, and changed the time per iteration by -5% to
    # +8%. Opt-in until runs of real likelihoods confirm it.
    member_settings: tuple | None = None
    # member_epochs_limit: a member from random weights stops at this multiple of the run's
    # staircase (training.schedule_epochs: 401 epochs for 1e-4, 0.3, 75, 1e-6, 100), whatever its
    # settings, so that one setting cannot make the iteration wait for it. None: no limit. A
    # member's own schedule can run longer than the run's where its loss stays above the plateau
    # rule's threshold (without the training domain, a 16D twin's member ran 948 epochs); members
    # that resolve a comb run 1.7-2.6 times a default training, so a limit below about 2 can stop
    # them.
    member_epochs_limit: float | None = None
    # target_tail: the far tail of the training targets compressed, in units of acquisition.target_temperature x
    # ndim / 2 (D' below): a depth d = best - y beyond D' becomes D' (1 + ln(d / D')), continuous with a continuous
    # first derivative, monotonic, and the identity within D' of the best (training/target_tail.py). The training
    # set's files keep the true values; the network, its msre loss, its ESS floor and output scale, the members'
    # selection set and the audit's fine-tunes see the compressed ones, and the error at a tempered batch compares
    # the expanded predictions with true values. 1000 by default since 3 December 2026 (Steen); null: the targets as
    # they are. WHY: in wide boxes a few design points thousands of times deeper than the posterior set the output
    # scale (CLOE, 44 parameters, +-25 whitened sigma: 107 of 3100 below -1e6, to -3e8; target spread 8.6e6, 1.5e5
    # capped). Full loops on the real CLOE likelihood, seed 42: the hand-over came at network 8 instead of 25 at +-25
    # sigma (28 333 true evaluations against 83 449, the last tempered chain within 0.24 sd of the control's), 6
    # instead of 11 at +-20, 5 instead of 10 at +-15, and 5 as before at +-10 sigma (29 of 3100 points beyond D'),
    # where all five boost batches were lower than the control's (0.471 against 0.52 after five) and the corrected
    # ln Z the same. On a 58-parameter Gaussian (2460 of 3100 design points beyond D') it was ahead of its control at
    # every network (8.4 against 9.8 at network 11) and its late false maximum was 18 times lower. Near a posterior the compression is the identity: a run whose training
    # sets hold no point beyond D' trains on the same arrays as without it. docs/target_tail.md has the tables.
    target_tail: float | None = 1000.0
    # target_tail_boosts: target_tail in the trainings of the boost phase as well (true by default; no effect when
    # target_tail is null). WHY: without it the boosts train on the uncompressed tail again; at +-25 whitened sigma
    # the first network trained on boost points had a scatter of 4.04 at its boost batch with it and 4.51 without,
    # and at +-10 sigma every boost batch was lower with it.
    target_tail_boosts: bool = True

    @property
    def member_combine_method(self):
        """member_combine in effect: auto is weighted where the pilot runs (member_pilot), else keep."""
        if self.member_combine == "auto":
            return "weighted" if self.member_pilot else "keep"
        return self.member_combine

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        factor = float(d.get("augment_schedule_factor", 3.0))
        members = int(d.get("members", 1))
        if members < 1:
            raise ValueError("training.members must be at least 1 (1: one training per network, as before)")
        share = float(d.get("selection_share", 0.1))
        if not 0.0 < share < 1.0:
            raise ValueError("training.selection_share must lie between 0 and 1")
        margin = float(d.get("member_margin", 0.2))
        if not 0.0 <= margin < 1.0:
            raise ValueError("training.member_margin must lie in [0, 1)")
        threads = d.get("member_threads")
        if threads is not None and int(threads) < 1:
            raise ValueError("training.member_threads must be at least 1")
        device = str(d.get("member_device", "auto"))
        if device not in ("auto", "cpu", "gpu"):
            raise ValueError("training.member_device must be auto, cpu or gpu")
        pilot = int(d.get("member_pilot", 0))
        if pilot < 0:
            raise ValueError("training.member_pilot must be at least 0 (0: no pilot)")
        if pilot and members < 2:
            raise ValueError("training.member_pilot needs training.members of at least 2")
        pilot_steps, pilot_walkers = int(d.get("member_pilot_steps", 20000)), int(d.get("member_pilot_walkers", 256))
        if pilot_steps < 4 or pilot_walkers < 2:
            raise ValueError("training.member_pilot_steps must be at least 4 and member_pilot_walkers at least 2")
        pilot_depth = d.get("member_pilot_depth")
        if pilot_depth is not None and not float(pilot_depth) > 0:
            raise ValueError("training.member_pilot_depth must be positive")
        random_start_weights = str(d.get("random_start_weights", "last"))
        if random_start_weights not in ("best", "last"):
            raise ValueError("training.random_start_weights must be best or last")
        pilot_score = str(d.get("member_pilot_score", "corrected"))
        if pilot_score not in ("corrected", "rms"):
            raise ValueError("training.member_pilot_score must be corrected or rms")
        combine = str(d.get("member_combine", "auto"))
        if combine not in ("auto", "keep", "weighted"):
            raise ValueError("training.member_combine must be auto, keep or weighted")
        within = float(d.get("member_combine_within", 2.0))
        if not within >= 1.0:
            raise ValueError("training.member_combine_within must be at least 1 (1: the best members only)")
        combine_margin = float(d.get("member_combine_margin", 0.1))
        if not 0.0 <= combine_margin < 1.0:
            raise ValueError("training.member_combine_margin must be in [0, 1) (the fraction by which the average's "
                             "pilot error must be lower than the kept member's)")
        sampled = str(d.get("member_combine_sampled", "kept"))
        if sampled not in ("average", "kept"):
            raise ValueError("training.member_combine_sampled must be average or kept")
        if combine == "weighted" and not pilot:
            raise ValueError("training.member_combine: weighted needs training.member_pilot (the weights are the "
                             "members' pilot errors)")
        if not factor >= 1.0:
            raise ValueError("training.augment_schedule_factor must be at least 1 (1: the ordinary schedule)")
        weight_decay = float(d.get("weight_decay", 0.01))
        if not weight_decay >= 0.0:
            raise ValueError("training.weight_decay must be at least 0 (0: Adam, no decay)")
        target_tail = d.get("target_tail", 1000.0)
        if target_tail is not None:
            target_tail = float(target_tail)
            if not target_tail > 0.0:
                raise ValueError("training.target_tail must be positive (in units of target_temperature x ndim / 2), "
                                 "or null for the targets as they are")
        tail_boosts = d.get("target_tail_boosts", True)
        if not isinstance(tail_boosts, bool):
            raise ValueError("training.target_tail_boosts must be true or false")
        settings = _member_settings(d.get("member_settings"), members, pilot, str(d.get("lr_schedule", "none")),
                                    bool(d.get("warm_start", True)))
        epochs_limit = d.get("member_epochs_limit")
        if epochs_limit is not None:
            epochs_limit = float(epochs_limit)
            if not epochs_limit >= 1.0:
                raise ValueError("training.member_epochs_limit must be at least 1 (a multiple of the run's schedule)")
            if members < 2:
                raise ValueError("training.member_epochs_limit needs training.members of at least 2")
            if str(d.get("lr_schedule", "none")) != "plateau":
                raise ValueError("training.member_epochs_limit needs lr_schedule: plateau (its unit is the "
                                 "plateau schedule's staircase)")
        return cls(
            weight_decay=weight_decay,
            target_tail=target_tail,
            target_tail_boosts=tail_boosts,
            member_settings=settings,
            member_epochs_limit=epochs_limit,
            augment_schedule_factor=factor,
            members=members,
            selection_share=share,
            member_margin=margin,
            member_threads=None if threads is None else int(threads),
            member_device=device,
            member_pilot=pilot,
            member_pilot_steps=pilot_steps,
            member_pilot_walkers=pilot_walkers,
            member_pilot_depth=None if pilot_depth is None else float(pilot_depth),
            member_pilot_score=pilot_score,
            member_combine=combine,
            member_combine_within=within,
            member_combine_margin=combine_margin,
            member_combine_sampled=sampled,
            learning_rate=float(d["learning_rate"]),
            loss=str(d["loss"]),
            sigma_level=float(d["sigma_level"]),
            n_epochs=int(d["n_epochs"]),
            batch_size=int(d["batch_size"]),
            validation_split=float(d["validation_split"]),
            patience=int(d["patience"]),
            msre_ess_floor=float(d.get("msre_ess_floor", 0.1)),
            warm_start=bool(d.get("warm_start", True)),
            random_start_weights=random_start_weights,
            lr_schedule=str(d.get("lr_schedule", "none")),
            lr_factor=float(d.get("lr_factor", 0.3)),
            lr_patience=int(d.get("lr_patience", 75)),
            lr_min=float(d.get("lr_min", 1e-6)),
            lr_grace=int(d.get("lr_grace", 100)),
        )


@dataclass(frozen=True)
class SamplingConfig:
    sampler: str
    temperature: float
    n_walkers: int
    burn_in: int
    n_steps: int
    chunk_size: int = 5000  # steps per compiled chain segment (memory, not results)

    # Keep every thin-th step, strided AT WRITE TIME, so a thinned chain never allocates
    # the unthinned one. sampling/aies.py has supported this since the preallocated-buffer
    # change but nothing reached it: client.py did not pass it and this field did not
    # exist. 1 (the default) is the previous behaviour exactly.
    #
    # It is what makes a larger n_walkers affordable. The chain buffer is
    # n_steps/thin x n_walkers x ndim x 4 bytes, so at 100k steps and 31D:
    #
    #     216 walkers, thin 1  ->  2.49 GB      432 walkers, thin 1  ->  4.99 GB
    #     216 walkers, thin 5  ->  0.50 GB      432 walkers, thin 5  ->  1.00 GB
    #
    # Thinning does NOT reduce how many autocorrelation times a chain holds: rows and tau
    # shrink by the same factor, so rows/(tau/thin) = n_steps/tau is invariant. On the 31D
    # ridge tau ~ 5000, so thin 5 leaves 20000 rows at tau/thin = 1000 -- the same 20 tau
    # the unthinned 100k chain carried, at a fifth of the memory.
    #
    # The constraint is instead thin << tau, so the thinned series still resolves the
    # correlation: as tau/thin approaches 1 the series looks uncorrelated and tau becomes
    # unmeasurable. On these targets tau is 800-5000, so thin 5 has two to three orders of
    # magnitude of headroom. max(tau) is reported every run, so it is checkable.
    thin: int = 1

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        return cls(
            sampler=str(d["sampler"]),
            temperature=float(d["temperature"]),
            n_walkers=int(d["n_walkers"]),
            burn_in=int(d["burn_in"]),
            n_steps=int(d["n_steps"]),
            chunk_size=int(d.get("chunk_size", 5000)),
            thin=int(d.get("thin", 1)),
        )

@dataclass(frozen=True)
class DerivedConfig:
    """The derived-parameter emulator: x -> (derived_1, ..., derived_k).

    A separate network from the log-likelihood one, because the problem is different:
    smooth regression of a few quantities with no peak and no dynamic range to speak
    of, so a plain mean-squared error on standardised outputs rather than msre. Its
    inputs are only the parameters the derived ones can depend on (inputs: auto), which
    for CLASS-derived quantities means the cosmological parameters alone -- 6 of 27 on
    Planck. Give a list of names to override, or `all`.

    Annealing is the default here, unlike for the log-likelihood network: the concern
    recorded under TrainingConfig.lr_schedule is msre on a sparse iteration-0 design,
    which does not arise for this loss.

    Present in a run YAML, the emulator is retrained every iteration, so a likelihood on
    derived parameters can use it while sampling; absent, it is trained on demand by
    `python client.py derived RUN_DIR` with these defaults.

    3 x 256 from a sweep over 2/3/4 layers x 64/128/256 neurons, three seeds each, on the
    it3 data (8298 points) of the Planck NPIPE TT LambdaCDM run, scored as held-out error
    in units of the published Planck+DESI widths. Width mattered more than depth. 3 x 256
    had the lowest error on the hardest parameter, 100 theta_s (2.1% of sigma in the
    high-likelihood core, against 3.6% at 3 x 128), the smallest seed-to-seed spread
    there, and the lowest worst-case error over the whole box (11% of sigma). A fourth
    layer did not help (2.6%). It costs 81 s to train on those 8298 points, and about an
    eighth of the log-likelihood network's cost per evaluation.

    outlier_threshold: derived values further than this many bulk widths (the interquartile
    range of the parameter's finite values) from its median are left out of the training,
    with a warning (derived/emulator.py mask_outliers); null turns it off, and values
    beyond single precision are left out either way. A guard against finite values that
    mean nothing: an interacting dark sector run without its stability cut returned sigma8
    up to 2.8e50 at 4% of the first design, the model could not be built and the run
    stopped. On a synthetic set, one value of 1e6 among the 80 validation points made the
    first epoch the best, and the error of both derived parameters was 0.9 of their spread
    (0.01 without it). 1000 from the recorded derived values of 95 real runs (1830 columns, first and
    last training set): the boosts narrow the bulk to the posterior while the first design
    spans the prior, and the furthest real value was 127 widths out (100 theta_s on
    Planck+DESI). Only z_dec of two SIDR+DRMD runs was beyond 1000, with sentinels of 1e14
    at 4e10 widths. With nothing masked the fit is unchanged.
    """
    inputs: str | tuple[str, ...] = "auto"
    n_layers: int = 3
    n_neurons: int = 256
    activation: str = "alsing"
    learning_rate: float = 1e-3
    n_epochs: int = 3000
    batch_size: int = 256
    validation_split: float = 0.1
    patience: int = 200
    lr_schedule: str = "plateau"
    lr_factor: float = 0.3
    lr_patience: int = 50
    lr_min: float = 1e-6
    lr_grace: int = 100
    outlier_threshold: float | None = 1000.0

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        d = d or {}
        inputs = d.get("inputs", "auto")
        if not isinstance(inputs, str) and not (isinstance(inputs, (list, tuple)) and inputs
                                                and all(isinstance(name, str) for name in inputs)):
            raise ValueError("derived.inputs must be auto, all or a list of parameter names")
        threshold = d.get("outlier_threshold", 1000.0)
        if threshold is not None:
            if not float(threshold) > 0:
                raise ValueError("derived.outlier_threshold must be a positive number, or null for no check")
            threshold = float(threshold)
        return cls(
            outlier_threshold=threshold,
            inputs=str(inputs) if isinstance(inputs, str) else tuple(map(str, inputs)),
            n_layers=int(d.get("n_layers", 3)),
            n_neurons=int(d.get("n_neurons", 256)),
            activation=str(d.get("activation", "alsing")),
            learning_rate=float(d.get("learning_rate", 1e-3)),
            n_epochs=int(d.get("n_epochs", 3000)),
            batch_size=int(d.get("batch_size", 256)),
            validation_split=float(d.get("validation_split", 0.1)),
            patience=int(d.get("patience", 200)),
            lr_schedule=str(d.get("lr_schedule", "plateau")),
            lr_factor=float(d.get("lr_factor", 0.3)),
            lr_patience=int(d.get("lr_patience", 50)),
            lr_min=float(d.get("lr_min", 1e-6)),
            lr_grace=int(d.get("lr_grace", 100)),
        )


@dataclass(frozen=True)
class ConvergenceConfig:
    # gaussian_posterior_drift: the drift between the chains of successive networks is below
    # `threshold`. tempered_batch_scatter: the scatter of network minus truth at the tempered
    # batch was below `threshold` x sampling.temperature for `consecutive` networks running
    # (convergence/convergence.py, docs/tempered_convergence.md); `threshold` may then be
    # left out and is 1.2.
    threshold: float  # with metric tempered_batch_scatter: in units of sampling.temperature, and 1.2 when left out
    metric: str  # gaussian_posterior_drift, or tempered_batch_scatter (docs/tempered_convergence.md)
    max_iterations: int
    consecutive: int = 2  # tempered_batch_scatter only: networks running below the threshold
    # refused_floor (opt-in): at the tempered batch, a finite true value at or below the likelihood's refused value
    # (hpc/refused.py; no effect on a likelihood without one, or while an automatic one waits) is left out of the
    # network's held-out error as a refused point is, and counted. WHY: the scatter is a standard deviation, so one
    # batch point whose true value is 460 below the network's fails 1.2 T at T = 7 with 3000 points. In the thawing
    # quintessence run of the H0 advent calendar (December 2026) a few finite points 1e5 to 7.5e5 below the peak, at
    # the bounds of H0 and ln A, put the scatter above 100 T in 17 of 30 batches, and the loop never converged in 27 h,
    # while the batches without them were at 0.9 to 1.3 T from network 18 on (the report on those runs, 8 December
    # 2026). A value below the one given to points
    # the likelihood refuses says no more about the posterior than a refused point does. The points are trained on
    # with their true values as before. Not measured on a branch of that run: opt-in until it is.
    refused_floor: bool = False

    TEMPERED_THRESHOLD = 1.2  # measured (docs/tempered_convergence.md); not a field

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        metric = str(d["metric"])
        if "threshold" in d:
            threshold = float(d["threshold"])
        elif metric == "tempered_batch_scatter":
            threshold = cls.TEMPERED_THRESHOLD
        else:
            raise KeyError("threshold")
        out = cls(
            threshold=threshold,
            metric=metric,
            max_iterations=int(d["max_iterations"]),
            consecutive=int(d.get("consecutive", 2)),
            refused_floor=d.get("refused_floor", False),
        )
        if not isinstance(out.refused_floor, bool):
            raise ValueError("convergence.refused_floor must be true or false")
        if out.consecutive < 1 or (metric == "tempered_batch_scatter" and not out.threshold > 0):
            raise ValueError("convergence: consecutive >= 1; threshold > 0 for tempered_batch_scatter")
        return out


@dataclass(frozen=True)
class StorageConfig:
    # How a run writes its training sets (run/layout.py). increments (the default since
    # 26 November 2026): only the rows an iteration added (added_it_N.csv), with a whole file
    # for the first set and whenever the earlier rows did not stay as they were; on the Grendel
    # runs of Oct-Nov 2026 that is a tenth of the bytes. cumulative: data_it_N.csv whole at every
    # iteration, as runs did before. The sets read the same either way, through run/layout.py;
    # a script that opens data_it_N.csv itself finds it only for the first set of a run with
    # increments, and needs cumulative until it reads through run/layout.py.
    training_sets: str = "increments"
    # How a rank writes its journal of true calls (run/objective_calls.py). blocks (the default since 11 December
    # 2026): the records are kept in memory and written together, when the rank's share of a batch is done and
    # before a call when a block is due, which is at most once a second and never for more than a hundredth of the
    # rank's time. every: each record written at once and the file synced before a call at most once a second, as
    # runs did before: for a likelihood that kills its process inside evaluations shorter than a second or so,
    # where blocks would lose the fatal point. WHY blocks: on Grendel some ranks took 2 to 3 s per record in
    # working hours, four times a nuisance-only evaluation, and a batch waits for its slowest rank.
    call_journal: str = "blocks"

    CHOICES = ("cumulative", "increments")
    JOURNAL_CHOICES = ("blocks", "every")

    @classmethod
    def from_dict(cls, d):
        d = {} if d is None else d
        _validate_mapping(cls, d)
        out = cls(training_sets=str(d.get("training_sets", "increments")),
                  call_journal=str(d.get("call_journal", "blocks")))
        if out.training_sets not in cls.CHOICES:
            raise ValueError(f"storage.training_sets: expected one of {list(cls.CHOICES)}")
        if out.call_journal not in cls.JOURNAL_CHOICES:
            raise ValueError(f"storage.call_journal: expected one of {list(cls.JOURNAL_CHOICES)}")
        return out


@dataclass(frozen=True)
class Config:
    likelihood: LikelihoodConfig
    prior: PriorConfig
    acquisition: AcquisitionConfig
    model: ModelConfig
    training: TrainingConfig
    sampling: SamplingConfig
    convergence: ConvergenceConfig
    # Top-level `seed:`. Absent (None) leaves every RNG as it was. Set, it fixes the
    # prior design, the network initialisation, the walker start and the acquisition
    # draws -- but NOT the AIES proposals, which XLA reseeds regardless.
    seed: int = None
    # Optional `derived:` section. None (absent) trains no derived-parameter emulator
    # during the run; derived values are recorded with every true evaluation either way.
    derived: DerivedConfig | None = None
    # Optional `storage:` section: how the run's files are written (StorageConfig).
    storage: StorageConfig = StorageConfig()

    @classmethod
    def from_dict(cls, d):
        if d is not None:
            _validate_mapping(cls, d)
        config = cls(
            likelihood=LikelihoodConfig.from_dict(d["likelihood"]),
            prior=PriorConfig.from_dict(d["prior"]),
            acquisition=AcquisitionConfig.from_dict(d["acquisition"]),
            model=ModelConfig.from_dict(d["model"]),
            training=TrainingConfig.from_dict(d["training"]),
            sampling=SamplingConfig.from_dict(d["sampling"]),
            convergence=ConvergenceConfig.from_dict(d["convergence"]),
            seed=(None if d.get("seed") is None else int(d["seed"])),
            # as acquisition.audit and .boost: absent or false is off; null, true or {} every default
            derived=AcquisitionConfig._section(DerivedConfig, d, "derived"),
            storage=StorageConfig.from_dict(d.get("storage")),
        )
        if config.training.members > 1 and config.acquisition.boost is None:
            raise ValueError("training.members acts only on networks trained on boost points: it needs "
                             "acquisition.boost")
        # The extras are drawn beside the boosts only (Steen, 19 December 2026: never in the tempered phase).
        if config.acquisition.idle_points is not None and config.acquisition.boost is None:
            raise ValueError("acquisition.idle_points acts only in the boosts: it needs acquisition.boost")
        # The members train on the ranks that would evaluate the extras, in the same gap (docs/idle_points.md).
        if config.training.members > 1 and config.acquisition.idle_points is not None:
            raise ValueError("acquisition.idle_points cannot be combined with training.members above 1: the members "
                             "train on the ranks that would evaluate the extras")
        # With member_combine_sampled: kept the audit works on the kept member, the network the loop
        # samples, and a member it fine-tunes is network N in place of the average (client.py,
        # training/members.py audit_replaced). With average its fine-tunes would train the average.
        if (config.training.member_combine_method == "weighted" and config.acquisition.audit is not None
                and config.training.member_combine_sampled == "average"):
            raise ValueError("the members' average (training.member_combine: weighted, or auto with member_pilot) "
                             "with member_combine_sampled: average cannot be used "
                             "with acquisition.audit: the audit's fine-tunes would train the members' average "
                             "(member_combine_sampled: kept, the default, can)")
        return config

    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))
