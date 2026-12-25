# Moving from the first CLiENT

Nothing is required of a YAML that ran before, apart from what is listed here, but results will differ. Use the saved settings and
manifests when reproducing an older run. [CHANGES.md](CHANGES.md) says what is new.

## What changes results by default

| Setting | Default | To restore the old behaviour |
|---|---|---|
| `training.msre_ess_floor` | `0.1`: `msre`'s constant is raised while the weights collapse | `0.0` |
| `training.warm_start` | `true` | `warm_start: false` |
| `training.member_pilot_score` (runs with `member_pilot`) | `corrected`: each member's constant offset is left out of its score (19 November 2026) | `rms` |
| `training.weight_decay` | `0.01`: decoupled weight decay of the boost phase's warm-started trainings (1 December 2026); a run continued with this version decays from its next warm-started training | `0` |
| `training.random_start_weights` | `last`: a training of the boost phase from random weights (the first one after the background is fitted, `warm_start: false`, the members from random weights) keeps the weights at the end of its schedule (23 December 2026); a run continued with this version does so from its next such training. In a run with warm starts and one training per network only the first boost network differs, and the later ones follow it | `best` |
| `training.target_tail` (with `target_tail_boosts: true`) | `1000`: training targets deeper than 1000 x T x ndim / 2 below the best are compressed logarithmically in the arrays the network trains on, in the tempered loop and the boosts (3 December 2026); a run whose training sets hold no such point trains as before, and a run continued with this version compresses from its next training | `null` |
| `CLIENT_REFUSED_VALUE` (the cluster launcher, `hpc/`) | `auto:0.05`: refused points are left out until more than 5% of an acquisition or boost batch is refused, then they get the median of the design's finite values and are trained on (3 December 2026); a run started before keeps leaving them out | `auto:1` |
| `CLIENT_MAPPINGS_STOP` (the cluster launcher, `hpc/`) | `0.9`: a job ends after a committed acquisition once rank 0 holds more than 0.9 of the memory mappings the kernel allows, and is continued in a new job (9 December 2026). No result changes; a job that reached the limit died inside a training | `0` |
| `acquisition.boost.climb` | `whitened`: the boost's cooled walkers (and the mixing test's and the audit chain search's) climb in coordinates whitened by their own spread (7 December 2026). A boost whose climbs reached their maxima in box units finds the same modes, with fewer walkers left out; on rotated posteriors with very unequal widths it finds a mode where the box-unit climbs found none ([guide](docs/boost.md), "How the walkers climb") | `box` |
| `derived.outlier_threshold` | `1000`: derived values further than 1000 interquartile ranges from the parameter's median are left out of the derived emulator's training, with a warning (1 December 2026); an emulator with none left out is unchanged | `null` (values beyond single precision are left out all the same) |

These have no setting: the raw predictions are kept when the scalers change, a warm-started training of the boost phase keeps its last weights, the
selector commits ten candidates per pass (about 90% of the points differ and their distribution does not), an injection fits only the points
near the best, and the bridge evidence of a boost's mode or a region's cell fits its mixture to one half of the chain's walkers and bridges with
the other half (21 November 2026). Random rows of the chain, as before, made that ln Z 0.26 to 0.27 low on 44-parameter networks, and less with
fewer parameters ([guide](docs/boost.md), "Weights"): a boost's ln Z and its modes' weights differ from those of the same network sampled before.
Cached chains of a region of several cells (`posterior_it_N.npz`, derived chains) keep the weights they were drawn with until they are sampled
again. With `acquisition.audit.chain` (opt-in), a boost whose chain is that of the audit's last look takes the walkers which that look
cooled and climbed and does not cool them again (16 December 2026): the boost's modes and points are statistically those of before, not
number for number ([guide](docs/audit_optima.md), "The chain search").

The learning rate stays fixed unless `training.lr_schedule: plateau` is asked for, which real runs have done.

## What is written differently by default

None of these changes a result ([a run's files](docs/run_files.md)):

- Training sets are written as increments (`storage.training_sets: increments`, 26 November 2026): set N is the last whole
  `training_data/data_it_K.csv` followed by `added_it_<K+1>.csv` ... `added_it_N.csv`, and `derived_data/` likewise. A program
  of your own that opens `data_it_N.csv` must read the set through `run/layout.py` (`training_set(RUN, N)`) instead, or the
  run must say `storage: {training_sets: cumulative}`. A run continued from an older one writes increments from then on.
- Networks are saved without the optimizer's state; nothing loaded it.
- The journal of true calls (`objective_calls/rank*.jsonl`) is written in blocks (`storage.call_journal: blocks`,
  11 December 2026): the records and their format are the same, but a record reaches the disk with its block, not
  one by one, and each journal has its counts beside it (`rank*.counts.json`). A likelihood that kills its process
  inside evaluations shorter than a second or so needs `storage: {call_journal: every}` for its last point to be
  on disk.
- `run.json` names the commit of the checkout at the start of the job (`client.commit`), with `client.changed_to` when
  the checkout was changed under the running job and `client.earlier` for the commits of earlier jobs (9 December
  2026). Before, every rewrite took the checkout's commit of that moment, so a sync during a run changed the record.
- A profile study begun now keeps the finished nodes of its true stage in one `nodes.jsonl`; read them with
  `profiles.nodes.read_nodes`. A study with node files goes on writing node files.
- The bridge ln Z of a boost's mode, a region's cell and `client.py modes` comes with its standard error,
  `log_evidence_error` in `boost_it_N.json`, the modes file and the cells of a mixture, and the log's "+-" is that error
  (4 December 2026). `log_evidence_spread`, the spread of the bridge's three halvings that the log gave before, is still
  written; it is not an error ([guide](docs/boost.md), "Weights"). `hpc/analysis/evidence_summary.py` shows the error where a
  boost file has one and the spread where it has not. `bridge_log_evidence` returns the error only when asked
  (`return_error=True`); its estimate, spread and random numbers are those of before.
- Every boost writes `evidence` in `boost_it_N.json` and a line in the log (6 December 2026): ln Z of the network (the sum
  of its modes' bridge evidences) and ln Z with the true values at the boost's points, with errors, `approximate: true`
  for density-filtered points ([guide](docs/boost.md), "The evidence"). Nothing else in the file changes; the corrected
  mode weights of a filtered boost stay withheld.
- With `acquisition.fast_slow.boost_k` the errors of that second ln Z (`correction_error` and `error` of `evidence.corrected`
  in `boost_it_N.json`, and the log's "+-") are taken over the clusters from 25 December 2026 on, and are larger: 1.0 to 1.9
  times for the correction and 1.0 to 1.5 times for the total on the real runs so far. `error_unit` (`cluster` or `point`)
  says which a file has; a file without the key was written before, with the error over the points, and is not
  rewritten. The values of ln Z, `effective_fraction`, `false_fraction` and `reliable` do not change, nor does anything
  in a boost without clusters.
- With `acquisition.audit.chain` (opt-in), an audit that ran a settling fine-tune checks the settled weights with the
  chain search as well as the climbs (6 December 2026; [guide](docs/audit_optima.md), "The chain search"). Its `clear`
  and `highest_excess` can then say not clear where the climbs alone said clear, and `final_search` gains
  `chain_summits` and `weights_digest`. It makes no true call, and the boost's sampling takes that look's chain. Every
  settled audit's `final_search`, with the chain search or without, now says `stage: settled`.
- The `search` of `boost_it_N.json` (the mode search's info) gains `climb`: `whitened` or `box`, the climb it used
  (7 December 2026).
- The `search` of `boost_it_N.json` gains `cooled_walkers: reused` when the boost took the cooled walkers of the audit's
  last look (16 December 2026). With `acquisition.audit.search_ranks` (opt-in) the audit's report gains `search_ranks`,
  the largest number of ranks one of its searches used.

## What is refused now

- An unknown key anywhere in the YAML, or a value out of range. `acquisition.audit: false` is off (it gave an audit with all defaults).
- Fewer walkers than twice the number of parameters, before the initial design.
- A run without an objective identity cannot be continued: start a new run. A reviewed difference that leaves the objective unchanged needs
  `--accept-identity-change` once ([guide](docs/run_recovery.md)).
- `-s N` in a run that has gone further than network N: use `--rewind`, which moves the later files to `interrupted/` and deletes nothing. Do not
  delete files of earlier iterations of a run you mean to continue; committed files are checked at each start.
- A saved profile study whose manifest lacks a current key cannot be continued, or one that used a removed method: start a new study.
- `search_ranges` (10 November 2026) is such a key: a profile study made with an earlier client-f, 1D or 2D, cannot be continued
  with this one. Finish it with the client-f it was started with, or start it again.
- `hybrid_training_starts` (11 November 2026) is another: the same holds for a study made before it.

## Things that surprise people

- **`-i` disables the convergence test.** On a continued run `-i N` means N more iterations.
- **A continued run restarts at the last iteration**, since the final iteration of any run never acquires. The network is loaded, not trained again.
- **Drift is not an accuracy measure.** It shows that a run is progressing, and carries a factor-of-two scatter on a plateau.
- **A seeded run is statistically, not bitwise, reproducible.** The AIES proposals run under XLA, which discards seeds.
- **`sampler.chain()` returns numpy views** into the sampler's buffer: do not call `.numpy()` on them, or `sampler.reset()` while holding them.
- **Injection interacts with the ESS floor.** Keep `n_inject > alpha * n_samples / (1 - alpha)`, with `alpha` the floor. On curved degeneracies a
  quadratic fit puts its vertex off the ridge: measure before trusting it.
- **Comparing with results at 216 walkers:** 432 walkers have twice the effective sample size, so the same credible-metric value is not measuring the same thing.

## Verifying an install

```bash
python client.py input/_smoke.yaml -n smoke -i 2
```

takes about 20 s on the analytic banana. `python tests/release_smoke.py` runs the whole workflow, with boosts, evidence, modes, a profile and an export, in about three minutes.
