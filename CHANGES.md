# What this version adds

CLiENT as first released builds a network on the true likelihood in a tempered loop and samples it. This version keeps
that loop and adds what real, high-dimensional and non-Gaussian likelihoods turned out to need, and tools for inference
beyond the posterior. Most of it is opt-in: `input/recommended_near_gaussian.yaml` and `input/recommended_non_gaussian.yaml`
are the settings the real runs have used. [UPGRADING.md](UPGRADING.md) says what changes for an existing run or
setting; [PERFORMANCE.md](PERFORMANCE.md) has the speed and memory work with its measurements.

## The tempered loop

- **The loss.** `training.msre_ess_floor`, on by default: `msre`'s constant is raised until the weights' effective sample
  size holds, so that the loss does not collapse onto a few points when the design misses the peak. On a 29-parameter
  target the credible metric went from 260 times its noise floor to 8 times.
- **Warm starts.** `training.warm_start`, on by default, with the raw predictions kept when the scalers change: 2.95 and 2.54 times fewer
  epochs at 58 and 31 parameters, at equal or better accuracy.
- **The learning rate.** `training.lr_schedule: plateau`, opt-in, with a stopper that starts counting when the rate has
  reached its floor. Better on a dense design and worse on a sparse 58-parameter one; all real runs have used it.
- **Injection.** `prior.n_inject` and `acquisition.n_inject`: points from a quadratic fit. Both
  fit only the points near the best; on real likelihoods in a wide box the fit to all points put them thousands of
  log-units below the peak ([guide](docs/injection_window.md)).
- **The audit.** `acquisition.audit`: true evaluations at the network's own maxima before the acquisition chain runs. It
  corrects optimism only ([guide](docs/audit_optima.md)).
- **Stopping.** `convergence.metric: tempered_batch_scatter`: the scatter of network minus truth at the tempered batch is
  below 1.2 T for two networks running. A hand-over rule, not a certificate of accuracy ([guide](docs/tempered_convergence.md)).
- **The batch's own test.** Every acquisition reports the error of the network that chose it, at no extra true call.
- **Finite values below the refused value.** `convergence.refused_floor`, opt-in (9 December 2026): at the tempered
  batch a finite true value at or below the launcher's refused value is left out of the scatter as a refused point is.
  In one run of 30 networks a few finite points 10^5 or more below the peak kept the scatter above 100 T in 17 batches
  and the loop never converged ([guide](docs/tempered_convergence.md)). Not yet measured on a branch.
- **The far tail of the targets.** `training.target_tail`, 1000 by default (3 December 2026): depths more than 1000 x T x
  ndim / 2 below the best are compressed logarithmically in the arrays the network trains on, in the tempered loop
  and the boosts, so that a few design points thousands of times deeper than the posterior do not set the output
  scale. On the 44-parameter Euclid likelihood in whitened boxes of ±15, ±20 and ±25 sigma the loop handed over at
  networks 5, 6 and 8 instead of 10, 11 and 25, and at ±10 sigma as before, with lower errors at all five boosts
  and the same evidence ([guide](docs/target_tail.md)).
- **Fast/slow clusters.** `acquisition.fast_slow`, opt-in (10 December 2026): a tempered batch as
  clusters of k points that share their slow (cosmological) coordinates, the other members' fast coordinates drawn
  from the network's tempered distribution there, each cluster evaluated on one rank so that k - 1 of its k true
  evaluations reuse the theory code's result. A repeat of the cosmology was measured at 0.05 and 0.12 of a full
  evaluation on a 152- and an 82-parameter CMB run. At a fixed design, with a network standing in for the truth, a
  member was worth an independent point up to k = 8. `boost_k` and `design_k` (11 December 2026) put the boosts
  and the initial design in clusters as well, each off unless named. On real likelihoods of 16 to 152 parameters
  the runs with clusters in every phase handed over to their boosts earlier in wall time than the runs without,
  and since 13 December 2026 we run cosmological likelihoods with them, without injection and with training
  batch 256 ([guide](docs/fast_slow.md), with the settings).
- **Clusters of clusters.** `acquisition.fast_slow.outer`, opt-in (18 December 2026): a block of slow parameters that
  a cluster of `outer.k` cosmologies shares, each cosmology a cluster of `k` as before; in the tempered batches, and
  with `outer.boost_k` and `outer.design_k` in the boosts and the design. Made for CLASS++'s neutrino density
  matrices after a low reheating, which depend on the reheating temperature alone and cost about ten times the rest
  of a cosmology. Not yet measured on a real run ([guide](docs/fast_slow.md), "A block slower still").
- **Points for the idle ranks.** `acquisition.idle_points`, opt-in (19 December 2026), in the boosts only and for runs
  with `training.members` 1: beside every boost but the first, more points are drawn from the same network (through
  the boost's density filter where it has one), and the ranks off rank 0's socket evaluate them whenever they wait for
  rank 0 (`keep_cores: socket`, ranks bound with `mpirun --map-by core --bind-to socket`, `MPI_LAUNCHER` of
  `hpc/submit_client.sh`). At the next boost those evaluated take the place of as many of its own points, up to
  `share` of it, before it is drawn: every network has as many points as without the setting, at most one network
  older. A boost's report stands on its own draws and is completed with its extras at the next batch; `metrics.json`
  counts the extras apart (`idle_evaluated`, `idle_added`). Branched at the hand-over of the standard runs, it saved
  about 6 of 41 minutes per Planck (49 parameters) boost network, 6 to 7% of a whole run, and 2 to 3% in SINU, at
  the same accuracy at the first boosts. No extras beside the tempered batches, where the posterior still moves and
  the hand-over is decided on the network's own picks (Steen, 19 December 2026) ([guide](docs/idle_points.md)).
- **Speed and memory.** Batched selection, a preallocated chain buffer, `sampling.thin`, MPI workers that
  sleep while rank 0 trains, and the `chunked` schedule (`CLIENT_MPI_SCHEDULE`).
- **Reproducibility.** A top-level `seed`, for all but the AIES proposals, which run under XLA.

## The boosts

- **`acquisition.boost`**: from an iteration on, the new points are posterior samples of the network, the same number from each mode.
  Weights of separated modes come from per-mode evidences, and are also given corrected by the true values
  ([guide](docs/boost.md)).
- **What counts as a mode.** `mixing` decides by measured mixing in place of a fixed barrier; `mode_depth` leaves out modes far
  below the highest; `balance_floor` gives very light modes less than an equal share ([guide](docs/boost_modes_mixing.md)).
  Since 8 December 2026 the test places the chain's positions by the rule that forms its candidate basins; before, a basin
  holding a climb that stalled low on a slope took nearly every position, and basins the chain was never seen in stayed
  separate modes (up to 19 on an axion network, most of the boost's points on slivers of the main mode). Its climbs are
  whitened by the spread within the candidate basins, not across them, which on a two-mode SINU network had thrown about
  5% of them into the other mode (memory 0.40 where it is 0.96).
- **The modes' evidences.** Each is bridged between the mode's chain and a Gaussian mixture fitted to the other half of the
  chain's walkers, with its standard error, `log_evidence_error`. `bridge_split: ensembles` runs the chain as independent
  ensembles and bridges half of them against the others, which removes a small low bias from the coupling of one
  ensemble's walkers (about one error on a 44-parameter Euclid network) ([guide](docs/boost.md), "Weights").
- **The evidence of a boost.** Every boost reports ln Z of its network and ln Z with the true values at its points,
  Z = Z_network <exp(true - network)>, with errors; no extra true call. On twisted Gaussians of 10 to 40 parameters
  with an exact ln Z the second is within 0.001-0.005 of it from the second boost on, where the network's own is
  0.002-0.05 off. With the density filter it is marked approximate ([guide](docs/boost.md), "The evidence").
  Where the points come in clusters (`acquisition.fast_slow.boost_k`) the error of the correction is taken over the
  clusters (25 December 2026, `error_unit: cluster`): the network's error is correlated within a cluster, and on the
  saved boosts of 21 real runs the error over the points, which every boost gave before, was 1.0 to 1.9 times too
  small. The total error, mostly the bridge's, is 1.0 to 1.5 times what it was. Boosts without clusters are unchanged.
  Not `reliable` either when a part of a mode of the network is false (21 December 2026): more than 1% of the points
  of a mode that carries the evidence have a true value more than 50 below the network (`false_fraction`). One real
  boost beside a false maximum read 0.2 high, ten times its error, with 90% of its points effective; of 2411 earlier
  boosts with at least half their points effective no other is refused by the rule.
- **HMC for the modes' chains (opt-in prototype).** `sampler: hmc` samples each mode's T = 1 chain with the walkers as
  independent HMC chains on the network (dense mass matrix, step size and trajectory length tuned in a warm-up, the
  box's walls reflecting). AIES's autocorrelation time grows as about D^1.35, so its 10 000 steps missed ln Z by 0.17
  at 80 and by 10 at 160 parameters on twisted Gaussians with exact evidences. The chain runs in blocks of
  `hmc_iterations` until three checks between its independent walkers pass (`hmc_max_blocks`, 10): on a 160-parameter
  network 500 iterations left walkers in the tails and ln Z 0.34 low, which nothing else in the chain's record showed.
  A mode whose warm-up needs more than `hmc_fallback_leapfrog` (64) leapfrog steps per iteration is run by AIES: in
  thin slivers of region beside the main mode the step size collapsed and a 22-parameter boost stalled
  ([guide](docs/boost_hmc.md)). On the networks of real runs (21-24 parameters) HMC did no better than AIES, and on
  one axion network it missed a tail, so AIES stays the default; HMC is for about 80 parameters and more.
- **Where the network is believed.** `region` confines chains and searches to where verified boost points reach; `region_quantile`
  makes that reach robust against a far point ([guide](docs/boost_background_region.md)).
  Outside the region the chains' wall starts at the network's value at the surface where that is below the floor (21
  December 2026), so that the surrogate never rises on leaving the region: on two real runs with a thin degeneracy it
  rose by 3e4 to 1.5e5 and one or two of 256 walkers of the posterior chains stayed outside.
- **Training.** `background` puts a fixed quadratic under the network (`background_fit: least_squares` fits it by least
  squares to the rows near the best, as the injection does); `train_domain` trains only near the posterior;
  a warm-started training of the boost phase keeps the weights at the end of its schedule, and so does one from random
  weights (`training.random_start_weights: last`, the default since 23 December 2026: the first training of the boosts
  kept an early epoch in about four real runs in ten, with two to three times the error where it fell early in the
  schedule; `best` keeps the epoch of the lowest validation loss). The warm start stays the default in the
  boosts; `training.warm_start: false` (random weights) is for a likelihood on which warm-started networks stop improving
  ([guide](docs/boost.md)).
- **Several trainings per network.** `training.members` trains each network of the boost phase K times, the extra ones from
  random weights on ranks that would otherwise wait, and keeps one; the tempered phase trains every network once. With
  `training.member_pilot` it is chosen by true evaluations at each member's own posterior points, which catches false
  maxima that the boost points do not see; its score leaves out each member's constant offset, which changes no posterior
  (`training.member_pilot_score`). On GPUs each TensorFlow process takes one GPU with memory growth, so that
  the members share them (`training.member_device`), the TensorFlow processes of a node in turn over its GPUs
  ([guide](docs/members.md)). Wherever the pilot runs, the members' average, weighted by 1/pilot error², is scored at
  the pilot as one more candidate and becomes the network where it beats the kept member by more than 10%
  (`training.member_combine: auto`, the default; `keep` switches it off): 0.68 times the kept member's error on a
  58-parameter Gaussian, 0.85 where it was used on real axion runs, and no network made worse by more than 3% of 445;
  the next training still starts from the kept member. In a loop on an axion network-truth run with 12 members it
  waited until the comb was resolved and then gave 0.63-0.86 of the kept member's error; on a near-Gaussian
  44-parameter likelihood, where the warm member stayed ahead, it was never used. By default (`training.member_combine_sampled: kept`) the average is saved but the loop samples the kept
  member, which avoids the 1.9 times longer iterations that sampling the average cost and kept most of the gain; with
  `acquisition.audit` the audit works on that member, and a network it fine-tunes is the member, not the average; an audit
  that only adds points (its posterior pilot) leaves the average. `training.member_settings` (opt-in) gives the
  members from random weights settings of their own, cycled over them (a held learning rate, an input scale, the
  weights kept, weight decay, or a warm start), for the pilot to choose between; `training.member_epochs_limit` caps a
  member's epochs and `training.weight_decay` decays the Dense kernels of the boost phase's trainings. Replayed at exact
  posterior draws, four such members found a 20-peak comb at 108 000 boost points that the run's own members found
  only at 147 000, and lowered the error by 12% on a 44-parameter network truth, at 1.03-1.18 times a default
  training for the slowest member. In branch runs of seven analytic and network-truth runs they resolved a 15-peak
  comb six networks and a 20-peak comb more than ten networks earlier, at the same time per iteration; a run-wide
  weight decay helped five of them and made one worse, so the recommended list has a decayed second warm member for
  the pilot instead ([guide](docs/members.md), "Members with different settings"). On real likelihoods the list
  found no structure earlier and gave at most about 10% at 1.3-1.7 times the time per iteration, so it stays opt-in.
  `training.weight_decay` is 0.01 by default (1 December 2026) and decays the boost phase's warm-started trainings
  only: one training per network with it had 0.87-0.97 of the undecayed error at equal true evaluations and time on
  the CLOE 44-parameter LambdaCDM and LambdaCDM + m_nu runs and the 49-parameter Planck run, worth 15-20% of the boost
  evaluations; `weight_decay: 0` restores the earlier behaviour.
- **Which points.** `density_filter` selects posterior candidates by the density-deficit rule ([guide](docs/posterior_density_boost.md)).
- **How the walkers climb.** The boost's cooled walkers climb to their maxima in coordinates whitened by their own spread
  (`climb: whitened`, the default since 7 December 2026) instead of in box units. On rotated twisted Gaussians with 40
  parameters the box-unit climbs ended a median 16 log-units under the maximum, and those runs' boosts dropped 400-500 of
  512 walkers or found no mode at all; whitened, every climb ends within the barrier at 10 to 160 parameters
  ([guide](docs/boost.md), "How the walkers climb").
- **The audit in boost iterations.** `audit.chain` looks where the tempered chain's cooled walkers climb to, and `audit.posterior`
  evaluates cooled walkers and fine-tunes when the network is too high there. With `audit.chain`, the final check after a
  settling fine-tune looks with the chain as well as the climbs (6 December 2026): on a 40-parameter network the climbs
  alone reported clear with +5.9 and the boost's chain then found a summit 19.7 above the best true value.
  When the sampling step takes the chain of the audit's last look, the boost takes that look's cooled walkers and
  summits as well and does not cool them a second time (16 December 2026).
  `input/recommended_near_gaussian.yaml` has `audit.chain` from 21 December 2026: two real networks had a maximum on
  the surface of the region that the climbs cannot hold and the cooled walkers found ([guide](docs/audit_optima.md)).
- **The audit's searches on several ranks.** `audit.search_ranks`, opt-in (16 December 2026): the climbs of a search are
  divided among the MPI ranks, which otherwise wait while rank 0 searches. The maxima are the same up to rounding. Each
  rank which climbs runs TensorFlow (about 1 GB). On four laptop ranks a search of 12 672 starts took 90 to 103 s
  compared with 129 s. On a cluster node of 40 ranks, where rank 0 has 16 TensorFlow threads, the searches of two real
  runs were 1.4 to 2.8 times slower with the key: leave it off there ([guide](docs/audit_optima.md), "The search on
  several ranks").

## The analysis of a finished network

- **True profiles.** `client.py profiles`, in one and two dimensions: a hybrid scan of the network and residual Newton on the true
  objective, with budgets, journals and resume ([1D](docs/create_profiles.md), [2D](docs/create_profiles_2d.md), [methods](docs/hybrid_optimisers.md)).
- **Back into the run.** `client.py augment` adds a profile's true evaluations to the training set, for a region the acquisition
  does not reach ([guide](docs/augment_training.md)).
- **Domain splitting.** `client.py combine` joins runs on adjacent boxes into one emulator ([guide](docs/combine.md)).
- **Export.** `client.py export` writes a network as a TensorFlow SavedModel that loads without CLiENT ([guide](docs/export.md)).
- **Derived parameters.** Recorded with all true evaluations; emulated, added to chains and profiled through `client.py derived`
  and `derived-view` ([guide](docs/derived_parameters.md)). Finite values that mean nothing (σ8 = 2.8e50 where a model is
  unstable) are left out of the emulator's training with a warning, `derived.outlier_threshold`; they stopped a run before.
- **The evidence.** `client.py evidence`, with the BEST nested sampler, in the run's own prior convention ([guide](docs/evidence.md)).
- **Modes.** `client.py modes` for any saved network.
- **Another prior for a logarithm.** `--linear-prior NAME ...` in `hpc/analysis/report.py` and `true_check.py`: the posterior
  of a saved network with a prior flat in 10^p for parameters p sampled flat in p, and its true check ([hpc](hpc/README.md)).
- **Narrower ranges off the grid of a 2D profile.** `search_ranges: {name: [low, high]}` searches parameters that are not on the
  grid only there, in the scan and the true stage, for a parameter with several separated maxima at fixed grid values
  ([2D](docs/create_profiles_2d.md)). A node is then the profile over that range.
- **Scan walkers started from training points.** `hybrid_training_starts: n` starts `n` of each node's walkers from the best
  training points near the node instead of the network's best point, for a profile with a branch the scan's steps do not reach
  ([guide](docs/hybrid_optimisers.md)). Opt-in; measured on one network.

## Running

- **Safe continuation.** Phase records with hashes, a run lock, the objective identity, `--rewind`, call journals
  ([guide](docs/run_recovery.md)).
- **Real likelihoods on a cluster.** [`hpc/`](hpc/README.md): the launcher with an explicit training box, refused points (a training label switched on by the
  run's own acquisitions, by default) and a call journal; the CLASS++ build a run asks for (`CLASSPP_GUARD_DIR`, `CLASSPP_BUILD_DIR`), and the CLiENT and CLASS++ commits recorded
  in `logs/backend_<job>.json`; `CLIENT_HPC_DIR` for a site that keeps its runs and logs in a folder of its own; true checks and
  corrected evidences; branches of a run at its boost start (`--at`) or inside the boosts (`--train-from`); true profiles, with
  `make_config.py --hybrid-hops` and `--gtol` for the network scan.
- **Long jobs.** The launcher ends a job after a committed acquisition once rank 0 holds more than 0.9 of the memory
  mappings the kernel allows (`CLIENT_MAPPINGS_STOP`, 9 December 2026), to be continued in a new job: compilations leave
  1400 to 2300 mappings per iteration, and jobs of 30 to 40 iterations died inside a training at the limit
  (`hpc/mappings.py`).
- **Refused maxima in the audit.** `CLIENT_REFUSED_AUDIT=1`, opt-in (9 December 2026): a network's audit with more than
  the share of its calls refused switches the automatic refused value on, which the acquisition and boost batches alone
  did not do in a run whose network kept maxima in a refused corner of its box (`hpc/refused.py`).
- **The commit a run began with.** `run.json` names the checkout's commit at the start of the job and says when the
  checkout changed under it (`client.changed_to`); the log warns once ([a run's files](docs/run_files.md)).
- **Strict settings.** Unknown keys and out-of-range values are refused.
- **Smaller runs.** Networks are saved without the optimizer's state (two thirds of every file, never read);
  `storage.training_sets: increments`, the default, writes only the rows each iteration added (a tenth of the bytes
  of the training sets of the October–November 2026 runs; `cumulative` writes every set whole, as before); `python client.py index RUN` and `RUN/run.json` list what a run
  holds per iteration; the true stages of a new profile study keep their nodes in one journal instead of a file per
  node ([guide](docs/run_files.md)).
- **The journal of true calls is written in blocks** (`storage.call_journal: blocks`, the default; `every` writes each
  record at once, as before). It was the one thing written per evaluation on every rank: on a cluster's shared file system a
  forced write took 0.04 to 0.2 s, up to a fifth of a 0.9 s evaluation, and one that took longer than a second was
  repeated before every call; a batch waits for its slowest rank. A rank now
  writes when its share of a batch is done and before a call when a block is due, for at most a hundredth of its
  time; the counts per stage are kept beside each journal, so the journals are no longer read again after every
  acquisition ([guide](docs/run_files.md), [what is on disk when](docs/run_recovery.md)).

## Deliberately not here

Measured and left out: input whitening (18 to 45 times lower validation loss, and a worse credible metric: it reparameterises the
target into radial form, exact only where one covariance describes the posterior everywhere), model transfer (its benefit was non-monotonic in
iteration), and the Muon and K-FAC-preconditioned optimisers (10.6 times slower per epoch; the preconditioner recovered 11 to 55% of a
harmful effect). The acquisition's own whitening and the whitened quadratic fit are core machinery and share only the word.

Removed before this release because no real run asked for them: the audit's `ascent` and `jit_compile`, `sampling.adaptive`, the `dynamic` MPI
schedule, the settings that only brought back earlier behaviour (`inject_window`, `batch_size`, `warm_start_preserve_function`, `warm_start_weights`,
`--adopt-legacy`), and in true profiles `coarse_stride`, the Gaussian-process corrected stage, Py-BOBYQA and the keys that chose them.
