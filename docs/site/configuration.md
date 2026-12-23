# Configuration and defaults

The [complete field inventory](_generated/reference/configuration.md) is regenerated from `config/config.py` and `profiles/config.py` during every documentation build. It records field types and omitted-field defaults, using explicit YAML parser fallbacks when they differ from constructor defaults. It does not import TensorFlow or a likelihood backend.

## Defaults and recommended settings

Most new methods are opt-in, so a run that takes only the defaults is not the method of the real runs. `input/recommended_near_gaussian.yaml` and `input/recommended_non_gaussian.yaml` are complete configurations with those settings; [the boost guide](_generated/library/docs/boost.md#two-recommended-settings) says which to take.

For a cosmological likelihood through Cobaya, add fast/slow clusters to either of them: [the guide](_generated/library/docs/fast_slow.md#settings-for-a-cosmological-likelihood) has the settings of the real runs (clusters in the design, the tempered batches and the boosts, no injection, training batch 256).

## Read absence, null and an empty mapping differently

- An **absent** `acquisition.audit` disables the audit, and so does `audit: false`. `audit: {}` activates default audit settings, as do `audit: true` and, in this parser, `audit: null` (converted to an empty mapping). The same holds for the top-level `derived` section.
- An **absent** `acquisition.boost` disables boosting, and so does `boost: false`. `boost: {}`, `boost: true` and `boost: null` do not form a valid boost: `n` and `start_iteration` are required.
- An absent `derived` section disables emulator training. Use an explicit mapping to configure it.
- Types are not a substitute for validation: e.g. boost `walkers` must be even and at least four, `steps` at least 100, `region` greater than one, and `mixing` strictly between zero and one.

## Current behaviour at a glance

| Setting | Default when omitted | Interpretation |
|---|---|---|
| `training.warm_start` | `true` | Transfer the preceding network's weights, with the raw predictions kept when the scalers change; `false` starts each network from random weights. A network warm-started after the boosts began keeps the weights at the end of its schedule; the ordinary loop keeps the epoch with the lowest validation loss, and for a training of the boost phase from random weights see the next row |
| `training.random_start_weights` | `last` | A training of the boost phase from random weights (`warm_start: false`, the first training after the background is fitted, the members from random weights) keeps the weights at the end of its schedule, as a warm-started one does (the default since 23 December 2026: with the design points in the set the lowest validation loss often falls early, at two to three times the error); `best` keeps the epoch with the lowest validation loss ([guide](_generated/library/docs/boost.md)) |
| `training.members` | `1` | One training per network. `K` trains each network of the boost phase K times (rank 0 warm-started, the others from random weights on otherwise idle ranks; the tempered phase trains once; it needs `acquisition.boost`) and keeps one, chosen on held-out newest points or, with `training.member_pilot`, by true evaluations at each member's own posterior points, each member judged without its constant offset (`training.member_pilot_score: corrected`; `rms` keeps it); `training.member_device: auto` trains them on a GPU where their process sees one ([guide](_generated/library/docs/members.md)) |
| `training.member_combine` | `auto` | `weighted` where `training.member_pilot` is set, `keep` otherwise. `keep`: network N is the kept member. `weighted` (needs `training.member_pilot`; with `acquisition.audit` only when `training.member_combine_sampled` is `kept`, where a network the audit changes is its kept member) scores the average of the members whose pilot error is within `training.member_combine_within` (default 2) times the lowest, weighted by 1/pilot error², at the pilot's points, and makes it network N where its pilot error is lower than the kept member's by more than `training.member_combine_margin` (default 0.1); the next training starts from the kept member ([guide](_generated/library/docs/members.md)) |
| `training.member_combine_sampled` | `kept` | Where `member_combine` scores the average, the network the loop samples where network N is the average (its tempered chain, the boost's search and draws): its kept member, the average saved only, for what reads the run afterwards; or `average`, which costs up to `members` times the network calls in the loop ([guide](_generated/library/docs/members.md)) |
| `training.member_settings` | none | A list of settings cycled over the members from random weights (member k takes entry (k - 1) mod its length; `{}` is the run's own; rank 0 keeps the run's): `lr_hold` (epochs the initial rate is held before the plateau rule may lower it), `lr_patience`, `lr_factor`, `input_scale` (`rows`, `all`: every row of the training set, `prior`: the prior box), `random_start_weights`, `weight_decay`, and `start: warm` for a member warm-started from network N - 1. Needs `training.member_pilot`. Opt-in prototype ([guide](_generated/library/docs/members.md)) |
| `training.member_epochs_limit` | none | A member from random weights stops at this multiple of the run's plateau staircase (401 epochs for 1e-4, 0.3, 75, 1e-6, 100), so that no member's settings make the iteration wait much longer ([guide](_generated/library/docs/members.md)) |
| `training.weight_decay` | `0.01` | Decoupled weight decay (AdamW) of the Dense kernels in the boost phase's warm-started trainings: rank 0's from network N - 1 and a member with `start: warm`. A training from random weights is not decayed (the first after the boosts' start, the members from random weights), nor the tempered loop or the audit; `0` is Adam, as before 1 December 2026. A member's own `weight_decay` in `training.member_settings` is its own ([guide](_generated/library/docs/members.md)) |
| `training.target_tail` | `1000` | Depths beyond D' = `target_tail` x `acquisition.target_temperature` x ndim / 2 below the best become D' (1 + ln(depth / D')) in the arrays the trainings see (the identity within D'; the training set keeps true values), so that a few catastrophic design points do not set the network's output scale; `null` trains on the targets as they are, as before 3 December 2026 ([guide](_generated/library/docs/target_tail.md)) |
| `training.target_tail_boosts` | `true` | `training.target_tail` in the boost phase's trainings as well (and the members' selection set); `false` stops it at the boosts' start; no effect when `target_tail` is `null` ([guide](_generated/library/docs/target_tail.md)) |
| `training.lr_schedule` | `none` | No learning-rate annealing; the real runs use `plateau` |
| `training.msre_ess_floor` | `0.1` | Dynamic floor for the loss-weight ESS fraction |
| `prior.n_inject`, `acquisition.n_inject` | `0` | No extra quadratic-fit injection |
| `acquisition.fast_slow` | Absent | No clusters: every true evaluation has a cosmology of its own. `{k: 4, slow: auto, boost_k: 4, design_k: 4}` makes each point of a tempered batch, a boost and the design a cluster of points which share their slow (cosmological) coordinates, evaluated one after the other on one rank so that the theory code's result is reused; `acquisition.n_append` then counts clusters. Our setting for cosmological likelihoods ([guide](_generated/library/docs/fast_slow.md)) |
| `acquisition.idle_points` | Absent | No extras: the ranks wait while rank 0 trains and samples. `{}` (share 1.0, keep_cores socket) has the ranks off rank 0's socket evaluate extra points of the same network in that time, which take the place of as many points of the next boost; in the boosts only (needs `acquisition.boost`; none beside a tempered batch or the first boost, `after` for more); not with `training.members` above 1; needs ranks bound to sockets (`mpirun --map-by core --bind-to socket`, `MPI_LAUNCHER` of `hpc/submit_client.sh`). About 6 of 41 minutes saved per Planck boost network, 6 to 7% of a run, and 2 to 3% in SINU ([guide](_generated/library/docs/idle_points.md)) |
| `acquisition.audit` | Absent | No audit |
| `acquisition.boost` | Absent | No boost |
| `convergence.consecutive` | `2` | Number of preceding batch scatters for the true-evaluation criterion |
| `convergence.refused_floor` | `false` | `true`: a finite true value at or below the launcher's refused value is left out of the error at the tempered batch, as a refused point is, and counted in the log; without a refused value it has no effect ([guide](_generated/library/docs/tempered_convergence.md)) |
| `convergence.metric` | required | `gaussian_posterior_drift`, or `tempered_batch_scatter` for the criterion on true evaluations (then `threshold` may be omitted and is `1.2`, in units of the sampling temperature) |
| `boost.boosts` | `null` | The run's last iteration decides how many boosts there are |
| `boost.density_filter` | `false` | Unfiltered, equally allocated mode samples; the real runs use `true` |
| `boost.background`, `boost.region`, `boost.mixing` | `null` | Each extension is off |
| `boost.background_fit` | `crude` | With `background: quadratic`, the mean and covariance of the rows within T · ndim of the best and one scale; `least_squares` fits the quadratic by least squares to the rows within `boost.background_window` (16) times T · ndim / 2 of the best ([guide](_generated/library/docs/boost_background_region.md)) |
| `boost.region_quantile`, `boost.train_domain`, `boost.mode_depth`, `boost.balance_floor` | `null` | Each extension is off |
| `boost.bridge_split`, `boost.bridge_ensembles` | `walkers`, `null` | Each mode's bridge ln Z halves its chain's walkers at random; `ensembles` runs the chain as 2 or 4 independent ensembles and bridges half of them against the others |
| `boost.sampler`, `boost.hmc_iterations`, `boost.hmc_warmup`, `boost.hmc_max_blocks`, `boost.hmc_fallback_leapfrog` | `aies`, `500`, `300`, `10`, `64` | Each mode's T = 1 chain is AIES; `hmc` runs it as independent HMC chains on the network's gradient, 500 iterations after a warm-up of 300, repeated (at most 10 blocks) until checks between the walkers pass; a mode whose warm-up needs more than 64 leapfrog steps per iteration is run by AIES (prototype; [guide](_generated/library/docs/boost_hmc.md)) |
| `storage.training_sets` | `increments` | An iteration writes only the rows it added (`training_data/added_it_N.csv`), the first set and any set whose earlier rows changed whole; `cumulative` writes every set whole (`data_it_N.csv`), as runs did before 26 November 2026. The sets read the same either way ([a run's files](_generated/library/docs/run_files.md)) |
| Profile `retrain`, `added_points` | `false`, `0` | Use saved network without pre-profile training |
| Profile `chain_length` | `2` | Short deterministic continuation chains |
| Profile `region` | `run` | A network trained on boosts is searched inside the region of its boosts; `null` is the bare network |

The `boost.*` shorthand above means keys inside `acquisition.boost`.

## Inputs and compatibility

The training YAML and profile YAML are different schemas. Put a setting in the command's own configuration; the profile CLI can print resolved settings with `--dry-run`. Both reject settings they do not know, and the run stops before its initial design when a loss, an activation or the number of walkers does not fit the problem.

Resume preserves the settings required to reproduce an existing study. A default does not authorise changing the method or domain of a saved profile study. See [migration notes](_generated/library/UPGRADING.md) and [profile resume rules](_generated/library/docs/create_profiles.md).

## Limits and conditional settings

Detailed allowed values and interactions are maintained beside their workflows:

- [Training, sampling and ordinary acquisition](_generated/library/README.md#configuration)
- [Audit budgets and failure handling](_generated/library/docs/audit_optima.md)
- [Boost settings](_generated/library/docs/boost.md) and [density selection](_generated/library/docs/posterior_density_boost.md)
- [Profiles](_generated/library/docs/create_profiles.md) and [2D restrictions](_generated/library/docs/create_profiles_2d.md)
- [Derived emulator settings](_generated/library/docs/derived_parameters.md)

The generated inventory lists every schema field; it is not a claim that every positive value or every combination is supported. The parser and workflow validation remain authoritative.

## Conditional convergence and phase limits

For `metric: tempered_batch_scatter`, omitting `threshold` gives `1.2`; for `gaussian_posterior_drift`, `threshold` is required. The generated table marks this condition explicitly. `consecutive` must be at least one, and `tempered_batch_scatter` requires a positive threshold. Its units are multiples of `sampling.temperature`, not absolute native log probability.

`acquisition.boost.boosts` limits scheduled boost-phase iterations when no explicit `-i` is supplied. A no-mode fallback still consumes a phase iteration. It does not promise a fixed number of successful posterior batches. The effective end is also limited by the run's iteration ceiling. A saved early start in `boost/start.json` is respected on continuation. See [handover semantics](workflow.md#true-evaluation-convergence-and-early-boost-handover).

The profile `region` setting differs from boost `region`: `run` inherits a saved region, `null` disables it, and a positive number overrides the edge. If the selected network has no saved region, the bare network is used. See [region-aware profiles](inference.md#profiles-inside-a-saved-boost-region).
