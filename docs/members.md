# Several trainings per network (`training.members`)

`training.members: K` trains every network of the boost phase K times on the same training set
with the same settings and keeps one. Rank 0 trains it as before (warm-started from the previous
network when `training.warm_start` is on, the default). K - 1 members are trained from random
weights, each with its own seed, on ranks that would otherwise wait for the next evaluation: during
a training only rank 0 works, and on a cluster the other ranks' cores are idle for the whole of it.
Members left over when the run has fewer ranks than members are trained on rank 0 after its own
network. The members from random weights keep their last weights, or the epoch of their lowest
validation loss with `training.random_start_weights: best` ([boost.md](boost.md)).

It is a feature of the boosts. The members act from the first training on boost points (the
network after the boosts' start, `acquisition.boost.start_iteration` or the hand-over of
`tempered_batch_scatter`) on; every network of the tempered phase, the hand-over's included, is
trained once, as without the key, and a run without `acquisition.boost` that sets it is refused.
The log says so at the start (`training.members: K trainings of every network trained on boost
points`).

```yaml
training:
  members: 4              # 1 (the default): one training per network, as before
  selection_share: 0.1    # of the points acquired since the previous training, held out to choose
  member_margin: 0.2      # the warm network is kept unless another is better by more than this
  member_threads: 8       # TensorFlow threads of a member (default TF_NUM_INTRAOP_THREADS, else 4)
```

## How one is chosen

- **The selection set.** A share of the points acquired since the previous training (its boost or
  batch and its injection; the previous network's audit points are excluded, since the warm start
  has seen them) is held out from every member's training this time. Every member, the warm one
  included, is judged on points it has not seen; a warm network's own validation loss is partly
  in-sample. The points are trained on from the next network on. The draw has its own generator,
  so the run's other draws are unchanged.
- **The choice.** The selection loss is the training loss (msre) on the selection set. The warm
  network is kept unless a member from random weights has a selection loss lower by more than
  `member_margin`; without a warm network (warm start off, or the first training after a background
  fit) the lowest is kept. A member that fails is never kept and is named in the log.
- **What is kept.** The chosen network becomes `trained_models/model_it_N.keras` and its history
  `training_history/history_it_N.csv`; the audit, the region, the boost and every later use see only
  it, and the next warm start starts from it. Every member is saved as
  `trained_models/members/model_it_N_memberK.keras` with `training_history/history_it_N_memberK.csv`
  (member 0 is rank 0's), and `trained_models/members/members_it_N.json` records the seeds, the
  starts, the epochs, the losses and which was kept and why. These are files of the training phase
  (`run.storage.phase_outputs`). The run's log has one line per training (`Members (...)`).

## The choice by true evaluations (`training.member_pilot`)

```yaml
training:
  members: 12
  member_pilot: 100         # points of each member's own posterior, evaluated with the true likelihood
  member_pilot_steps: 20000 # of its chain (T = 1, inside the network's region)
  member_pilot_walkers: 256 # at least 2 ndim (raised to that when lower)
  member_pilot_depth: null  # default: the msre scale 0.5 chi^2(sigma_level, ndim) below the best
  member_pilot_score: corrected # the rms without each member's constant offset; rms: with it (before 19 November 2026)
```

With `member_pilot: n > 0` the members are chosen after the region is built, by true evaluations,
and nothing is held out:

- **The points.** Every member samples its own posterior at T = 1 inside the region of rank 0's
  network (`acquisition.boost.region`; without a region, from the best distinct training points),
  each on the rank that trained it, and n of its points are drawn. The pool (n times the members
  that could be sampled) is evaluated once with the true likelihood on all ranks; the calls are
  journalled under the stage `members/itN`.
- **The score.** A member's pilot error is the rms of its prediction minus the truth over the pool's
  points that the truth or that member puts within `member_pilot_depth` of the best value known
  (the training set and the pool), after its constant offset has been removed
  (`member_pilot_score: corrected`, the default). The offset is the median of the member's error
  over the pool's points that the truth puts within the depth, the same points for all members (0
  when there are none). Points whose true value is not finite, or is the fixed value a
  launcher gives a point the likelihood cannot evaluate (`refused_value`), count for none. A member
  that puts a false plateau above the truth is judged where it puts its posterior; a member that
  misses a peak is judged where the truth is high. Points far below the best in both count for none.
  `member_pilot_score: rms` keeps the offset in the score, as before 19 November 2026.
- **The choice.** As by the selection loss: the warm network is kept unless another member's pilot
  error is lower by more than `member_margin`; without a warm network the lowest is kept.
- **The points afterwards.** Those with a finite true value join the training set before the
  audit, as the acquisition's do (they are true evaluations at points where some network puts its
  posterior). They are saved in `trained_models/members/pilot_it_N.csv` with the member that drew
  each, the truth, the derived parameters (`derived:NAME`) and every member's prediction; a run
  continued from the saved network N adds them again. `members_it_N.json` has `choice: pilot`,
  `pilot_score`, every member's `pilot_error` (the score used), `pilot_rms`, `pilot_offset` with
  its standard error and its mean error at its own points (`pilot_own_bias`), and the kept
  network's offset (`kept_offset`, `kept_offset_error`). The offset does not change a posterior or
  a profile; it shifts an evidence of that network by its full value. It is recorded, not
  applied. `hpc/analysis/member_pilot_scores.py RUN` scores a run's pilots again from these files
  with both scores.

Why: the selection loss judges the members where the previous network put its posterior, and a
loss averaged over points does not see where a member will put its own. On network 8 of branches
with `members: 12` of the two axion monodromy runs below, the member kept by the selection loss was
35.6 (H0WC) and 3.2 (PDP+) too high on average at the points of its own pilot chain (a chain held on
a false plateau weighs it more than a boost does: at the two networks' boost points the means were
+1.4 and +0.2); the H0WC one then repeated the setback in its boost (scatter 4.0 at the boost points
against 2.1-2.2 for every member from random weights at the same points). The pilot chooses member 5
(error 1.8) and member 7 (1.5, against 4.3 for the kept one); on PDP+ the rank correlation between
the selection loss and the pilot error was 0.19.

Cost: n times K true evaluations per network (1200 for n = 100 and K = 12), on all ranks, and one
chain per member, run in parallel on the members' ranks.

## Measured on two axion monodromy runs

The two axion monodromy runs on which random weights were compared with warm starts
([boost.md](boost.md), "Warm start is the default; random weights are an option": H0WC with omega
in [5.5, 60], PDP+ with omega in [2.5, 60]) were continued after network 7 with `members: 12` and
`member_pilot: 100` on 96 ranks, their settings otherwise unchanged, and compared with three other
continuations of the same runs: one warm-started training per network (the default), one training
from random weights (`warm_start: false`), and `members: 12` chosen by the selection loss. The
table has the scatter of network minus truth at each network's boost points, which no network had
seen.

| network | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|
| H0WC, member pilot | 1.26 | 1.26 | 1.27 | 1.37 | 0.67 | 0.45 | 0.27 | 0.19 | 0.17 | 0.14 |
| H0WC, warm start | 4.74 | 3.96 | 2.10 | 1.82 | 1.51 | 1.45 | 1.41 | 1.33 | 1.32 | 1.31 |
| H0WC, random weights | 1.36 | 1.14 | 1.22 | 1.11 | 2.99 | 1.52 | 0.41 | 0.27 | 0.21 | 0.15 |
| H0WC, selection loss | 3.97 | | | | | | | | | |
| PDP+, member pilot | 0.92 | 0.54 | 0.32 | 0.33 | 0.24 | 0.27 | 0.28* | 0.22 | | |
| PDP+, warm start | 1.11 | 0.50 | 0.31 | 0.33 | 0.29 | 0.25 | 0.20 | 0.22 | | |
| PDP+, random weights | 1.48 | 0.50 | 0.55 | 0.57 | 0.28 | 0.25 | 0.38 | 0.35 | | |
| PDP+, selection loss | 0.95 | 0.47 | | | | | | | | |

\* The main mode. The boost of that network found a second mode (9 walkers at omega near 26, weight
4e-4), and the density filter, which aims at the same training density in every mode, gave it 9261
of the 10 000 points (scatter 0.44 there, 0.43 over all of them). This is the boost's doing, not the
members'.

- **False maxima.** On H0WC the warm-started member had a false maximum at every network from 8 to
  12, at A_osc 0.02-0.04 and omega 25-45, where the true likelihood lies 30-70 below the best: it
  was 46-80 too high on average at the points of its own pilot chain, and its pilot error was 15-25
  against 1.2-2.3 for the member kept. Members from random weights had false maxima of their own at
  networks 12 and 13 (two each, 32-115 too high). At the other runs' boost points these networks are
  hardly worse than the rest (at network 10, 1.30-1.60 against 1.22-1.48): the boost points do not
  see the false maxima, the pilot does. Every choice from 8 to 12 rejected the warm network, and the
  run avoided the setbacks of the warm-started run (8 and 9) and of the run from random weights (12).
- **The fine structure.** At H0WC network 12 two members from random weights resolved the structure
  (validation loss 5-6e-4 against 0.8-1.8e-3 for the others) and the pilot kept one of them. From
  network 13 on the warm start carried the resolved state on: the warm network was kept at 13 and
  15-17, and at 14 member 7 replaced it (pilot error 0.23 against 0.38; 0.21-0.27 against 0.28-0.42
  at the boost points of every run). The run had at network 17 the error the run from random weights
  reached at 18 (0.14); the warm-started one stayed at 1.3.
- **Ranking among sound members.** Where no member has a false structure, the pilot ranks the members
  roughly as the boost points do (rank correlation 0.75-0.83 at H0WC 14, 0.55-0.73 at PDP+ 15).
  Where one has a false maximum, its pilot points can decide the ranking of the others: at H0WC
  network 11 three members put the rejected warm member's points 13-23 too high, inside the depth,
  which alone gave them pilot errors of 1.8-2.0 (1.08-1.12 without those points, two of them the
  lowest). The member kept had a scatter of 1.37 at its boost points, against 1.19 for the best of
  the three. The score prefers a network without a raised region about 20 below the best, which a
  profile would show, to one slightly better at the posterior's points. Scoring the others without
  the points of a member already rejected has not been tried.
- **The margin.** On PDP+ the warm network was kept at 10-14 and 16 and replaced at 8 (pilot error
  3.55 against 0.90), 9 (0.60 against 0.46) and 15 (0.24 against 0.19). At 9 the warm member was
  slightly better at the boost points of every run, at 15 the two were equal: for networks this
  close a margin of 0.2 is inside the pilot's noise. A margin above 0.39 would have kept the warm
  network at H0WC 14, which was worse at the boost points of every run. The run ended level with
  the warm-started one (0.22 at network 15) and below the one from random weights (0.35).

## The offset of a member (`member_pilot_score`, 19 November 2026)

Trainings on the same points differ by a constant as well as in their scatter. On an exact
58-parameter Gaussian (a branch with `members: 6` and `member_pilot: 100` of a run with 3000
points per boost, from network 21 on) the six members of network 21 had at exact posterior draws:

| member | offset | scatter | rms | pilot error, rms | pilot error, offset removed |
|---|---|---|---|---|---|
| 0 (warm) | −0.20 | 0.080 | 0.215 | 0.21 | 0.081 |
| 1 | −0.08 | 0.107 | 0.131 | 0.133 | 0.109 |
| 2 | +0.11 | 0.111 | 0.157 | 0.164 | 0.117 |
| 3 | +0.18 | 0.108 | 0.210 | 0.213 | 0.103 |
| 4 | −0.01 | 0.115 | 0.115 | 0.116 | 0.115 |
| 5 | +0.06 | 0.101 | 0.118 | 0.127 | 0.108 |

The pilot's 600 points rank the members as the exact draws do, but the rms kept member 4, whose
scatter is the largest, and rejected the warm network, whose scatter is the smallest, for its
offset. Without the offset the warm network is kept (0.081 against 0.103 for the best from random
weights). On network 8 of the two axion branches with `members: 12` (the offline test above) the
offsets are 0.1–0.5 against errors of 2–12, and both scores keep the same members (H0WC member 5,
1.93; PDP+ member 7, 1.48 without the offset, 1.50 with it); the warm H0WC network's false plateau
scores 12.4 without its offset against 12.5 with it. On that Gaussian the offsets of trainings on
the same data varied by about ±0.2 from network to network, as much as their scatter, so that for
an evidence the offset, not σ²/2, was the main error of a network.

## Averaging the members (`member_combine`, 27 November 2026)

Wherever the pilot runs (`member_pilot`), by default (`training.member_combine: auto`, since 29
November 2026; `weighted` asks for it whatever the default, `keep` switches it off) the pilot has one
more candidate: the average of the members whose pilot error is at most `member_combine_within` (default 2) times the
lowest, each weighted by 1/pilot error², normalised. The average is scored at the pool's points
exactly as the members are (`pilot_errors`, with `member_pilot_score`), and network N is the average
only if its pilot error is lower than the kept member's by more than `member_combine_margin`
(default 0.1), as a member from random weights replaces the warm one only when it is better by more
than `member_margin`. Otherwise, and when only one member is within the cut, network N is the kept
member, as without the key. No true evaluation is added. The kept member is chosen as before, and the
next training starts from it and reads the background from it (`warm_source`): an average cannot be
warm-started. By default the loop itself also goes on sampling the kept member, and the average is
saved for what reads the run afterwards (`member_combine_sampled`, below).

An average that is used is one flat Keras graph saved as `model_it_N.keras`, every member's layers
copied under `member<k>_` with their weights (`run/combine.py rebuild`, as `client.py combine` builds
its networks), and a `Rescaling` and an `Add` layer for the sum. The surrogate, the profile code's
copy at double precision and the export take it as they take one network. `members_it_N.json`
(`combine`) records the weights, the average's pilot error and offset, the kept member's pilot
error, `used` and the reason; `pilot_it_N.csv` has the average's prediction at the pool's points
(`pred_average`), and the log gives the verdict. The members' files, histories and metrics are as
before; the network's history and metrics are the kept member's.

**Why the check.** The average was measured on two sets of runs. Seven analytic runs with six members
each were scored at exact posterior draws. 22 axion monodromy runs with real likelihoods and 12
members (3–6 November 2026) were scored at the next network's pilot pool, 1200 points of the next
members' posteriors evaluated with the true likelihood. The table gives the scatter of
the network over the kept member's, as a geometric mean over the networks (1 where the kept member is
used):

| networks | average at every network | with the check (this setting) | networks where it is used | networks made worse by more than 5%, without / with the check |
|---|---|---|---|---|
| 58-parameter Gaussian (2 runs, 42 networks) | 0.68 | 0.68 | 42 (0.68) | 0 / 0 |
| combs and egg-boxes (5 runs, 218 networks) | 0.97 | 0.99 | 9 (0.72) | 2 / 0 |
| axion (22 runs, 185 networks) | 0.96 | 0.95 | 55 (0.85) | 32 (up to 1.56) / 0 (worst 1.03) |
| axion, the last network scored | 0.94 | 0.92 | 9 of 22 (0.70–0.95) | 4 (up to 1.43) / 0 |

Where the members are alike the average is better than any single member: errors correlated by 0.3
give sqrt(0.3 + 0.7/6) = 0.65 for six, and no number of members gets below sqrt(0.3) = 0.55. On the
Gaussian 0.68 of the error is about 2.2 times the boost points; on the axion runs 0.85 is about 1.4
times, where it is used.

The cut alone is not safe. A plain average dilutes a structure that only some members have found (a
comb's amplitude to 0.4–1.7 of 2.5, 6 to 86 times worse at exact draws); the cut drops those members,
whose pilot errors are then 10 to 100 times those of a member that has it, and a member with a false
maximum (15 to 25 against 1.2 to 2.3 in the two axion runs above). However, on the axion runs the warm
member is 1.5 to 2 times better than the members from random weights late in the boosts, and the
pilot errors understate that (network 13 of one zone: 0.038 against a median 0.060 at its pilot, 0.039
against 0.072 at the next pool), so that the cut lets the others in and the average was worse than
the kept member at 32 of 185 networks. Gates on the spread of the pilot errors did not prevent it:
averaging only where the median pilot error is within 1.1 times the lowest still made 3 networks
worse, within 1.25 made 11 worse, and averaging the last network only made 4 of 22 worse. Scoring the
average itself does: with no margin 8 axion networks were made worse (up to 1.44), since the weights
come from the same points; with 0.1 none of 445 by more than 3%; with 0.2 none, but the average was
used at 17 axion networks instead of 55.

Built from the saved members with the code here: network 40 of the Gaussian, all six within the cut,
0.045 at exact draws against 0.068 for the kept member; network 51 of the 20-peak comb, two members,
0.038 against 0.048; network 30 of the 10-peak comb, the warm member alone (the others 3 to 7 times its
error), unchanged.

**In a loop (on a cluster, 27-29 November 2026).** Branches of an axion network-truth run (its true
likelihood a saved network of an axion monodromy study, 22 parameters, so that every network is scored
at 6656 exact posterior draws) from its eighth network, all with 12 members, `member_pilot: 100` and
the audit off: a control that kept a member, a run that averaged and sampled its averages, and a run
with `member_combine_sampled: kept`. Up to network 14, where one member alone resolved the comb (0.86
at the exact draws against 2.8 for the median member), the check refused the average at every network
and the runs were identical. From network 15 on it passed at every network but one (network 21 of the
control, where the kept member's pilot error was low by chance):

| network | kept member (control) | the control's members averaged afterwards | the run that sampled its averages |
|---|---|---|---|
| 15 | 0.380 | 0.297 | 0.297 |
| 16 | 0.263 | 0.176 | 0.173 |
| 17 | 0.227 | 0.149 | 0.135 |
| 20 | 0.161 | 0.103 | 0.099 |
| 25 | 0.094 | 0.075 | 0.075 |
| 32 | 0.074 | 0.062 | |

**What it costs, and `member_combine_sampled`.** Sampling the average evaluates every member it holds.
In that run an averaged iteration took 146 minutes against 78: the tempered chain 24.4 minutes
against 3.4 (45 steps a second against 310), the boost's mixing test (its free chain and 8192 climbs)
40 against 4, the boost's draws and evaluations 15 against 6; the training was the same and no true
call was added. Most of the gain is the average itself (the third column against the fourth), so by
default (`member_combine_sampled: kept`, 28 November 2026) the average is saved as network N and the
loop goes on sampling the kept member: its tempered chain, the boost's search and draws, and a
continued run's acquisition (`sampled_source`). That costs nothing in the loop; the third column is
what it gives. The log says which network the loop samples; the boost's own error and evidence are
then the kept member's, and `hpc/analysis/evidence_summary.py` does not show that evidence as network
N's. Everything that reads the run's networks afterwards (the report, the true check, the evidence,
profiles, the export) reads the average, and pays for its members there once. `member_combine_sampled:
average` samples the average in the loop as well, as the fourth column's run did; beyond network 17
it added little (0.099 against 0.103 at network 20, the same within 1% from network 22 on), at about
twice the time per iteration. The run with `member_combine_sampled: kept`
saved exactly the third column up to network 20, where a new job changed its random state, and went
on at 0.078 at network 25 against its kept member's 0.091, with iterations as long as the control's.
The margin of 0.1 was chosen on the runs above.

**Where one member stays ahead.** On two runs of a near-Gaussian 44-parameter likelihood (Euclid's
CLOE, in whitened and in physical parameters) with 12 members, the check refused the average at all
35 networks: the warm member stayed ahead of the members from random weights (their median pilot error
1.2 to 2.5 times its), and the networks were the kept members, as with `keep`. The member runs' boosts
had 0.80–0.99 of the scatter of the runs with one training at the same network, but that is the
pilot's 1200 points per network in the training set: at the same number of posterior points the
member runs were as good, not better, from the third or fourth network of members on (on average 1.01
and 1.04 times the single training's scatter), both falling as the inverse square root of those
points with the same prefactor. Only the first network of members, where all 12 start
from random weights and the best is kept, was clearly better (0.35 and 0.66 of the single training's
scatter, which was poor there).

**The default (29 November 2026).** Since the members' trainings and their pilot are paid for anyway,
`member_combine: auto` scores the average wherever the pilot runs. The check keeps it out while a
structure is still being found and where one member is clearly ahead, and with
`member_combine_sampled: kept` it costs no time in the loop. Its cost comes afterwards: whatever
evaluates a run's networks evaluates all the members an average holds (12 times one network's cost
with 12 members), the chains and profiles of a report on the final network among them.

**With the audit (28 November 2026).** With `member_combine_sampled: kept` the audit works on the kept
member, the network the loop samples, as it works on network N without members. Where it leaves
that member's weights as they were, the saved average stays network N. This includes an audit that
only adds points: its posterior pilot (`acquisition.audit.posterior`) adds them at every network, and
they go to the next training. Where it changes the weights (a fine-tune, or a penalty trained in),
the changed member is saved as network N in place of the average, and `members_it_N.json` says so
(`combine.used` false, `combine.audit` true, the reason): the audit's points are trained into that
member alone, and an average of it with members that have not seen them is not what the pilot scored.
A continued run samples and warm-starts from that network. Until 28 November the average was replaced
whenever the audit added points: in a branch of the axion network-truth run with the audit (its
chain search and a posterior pilot of 150 points) the average passed at networks 16-23 and the
unchanged kept member was saved over it every time (0.266 against 0.201 at the exact draws at network
16). That branch resolved the comb one network later than the runs without the audit, and from network
21 on its averages were as good as theirs (0.093, 0.085 and 0.083 at networks 21-23). In the two CLOE
runs of 15 November the audit made no true evaluation at any of their 20 boost networks each (only at
networks 0-1 and 0-7 of the tempered phase), so there it would cost its search only. With `member_combine_sampled: average` the setting is still
refused with `acquisition.audit`, whose fine-tunes would train the averaged graph.

## Members with different settings (`member_settings`, 29 November 2026)

Several training settings change a network's error at the posterior by factors of 2 to 6, and which value is best
depends on the likelihood: the schedule, the input scale, the training domain and output scale, the weights kept.
`training.member_settings` gives the members from random weights settings of their own, so that the pilot, which
chooses by true evaluations, chooses between settings as well as between seeds, per run and per network, at no
extra wall time when the settings cost about the same. Opt-in: without the key every member has the run's settings.

```yaml
training:
  members: 6
  member_pilot: 100                  # needed: the choice is by true evaluations
  random_start_weights: last         # the default since 23 December 2026
  member_settings:                   # cycled over members 1 .. K - 1: here 1 R, 2 H, 3 H+P, 4 SA, 5 W
    - {}                                                   # R: the run's own settings
    - {lr_hold: 226, lr_patience: 25}                      # H: the rate held 226 epochs, then a 25-epoch staircase
    - {lr_hold: 226, lr_patience: 25, input_scale: prior}  # H+P: the same, inputs scaled by the prior box
    - {input_scale: all}                                   # SA: inputs scaled by every row of the training set
    - {start: warm, weight_decay: 0.1}                     # W: a second warm-started member, decayed
  member_epochs_limit: 2.0           # a member stops at twice the run's staircase (802 epochs for 401)
```

This list stays opt-in. On real likelihoods (1 December 2026, below) it found no structure earlier and gave at most
about 10% at 1.3-1.7 times the time per iteration of one training; it is for runs whose likelihood has a structure near
its resolution threshold, as the analytic combs below had. `training.weight_decay`, 0.01 by default, decays the
warm-started trainings in any case: rank 0 and W.

- Member k takes entry (k - 1) mod the list's length; `{}` is the run's own settings. Rank 0, the warm member, always
  has the run's settings, and the next training starts from the kept member whatever its settings
  (`transfer_warm_start` compensates a changed input scale).
- Keys: `lr_hold` (epochs the initial rate is held before the plateau rule may lower it; needs `lr_schedule:
  plateau`), `lr_patience` and `lr_factor` (the member's staircase), `input_scale` (`rows`, the rows trained on, as
  always; `all`, every row of the training set, the domain's outside included; `prior`, the uniform prior box),
  `random_start_weights`, `weight_decay`, and `start: warm`: a member warm-started from network N - 1 as rank 0 is,
  which keeps its last weights and trains from random weights where rank 0 does (the first training after the
  background is fitted). Anything else is refused when the configuration is read.
- The pilot judges every member other than rank 0 the same way, a warm-started one included; the margin protects
  only rank 0. `members_it_N.json` records each member's `settings` and `start`, and the log lists them before the
  training (`training.member_settings: member 1: ...`).
- Time. The iteration waits for the slowest member. With `lr_hold: 226, lr_patience: 25` the staircase still ends at
  epoch 401, the run's own; `training.schedule_epochs` gives a schedule's length on a loss below the plateau rule's
  threshold. A member's own settings can still lengthen its schedule where its loss stays above the threshold (without
  the training domain, a member on a 16-parameter likelihood with two modes ran 948 epochs against 401):
  `member_epochs_limit` stops a member from random weights at that multiple of the run's staircase. Trainings that
  resolve a comb run 1.7 to 2.6 times a default one by themselves, so a limit below about 2 can stop them.
- `weight_decay` (default 0.01 since 1 December 2026; `0` gives the earlier behaviour): decoupled weight decay,
  Keras's AdamW with Adam's betas and epsilon, of the Dense kernels only (the biases and the alsing activation's beta
  and gamma are left alone), in the boost phase's warm-started trainings: rank 0's from network N - 1 and a member with
  `start: warm`. Trainings from random weights are not decayed: the first after the boosts' start (where the background
  is fitted), the members from random weights unless an entry gives its own `weight_decay`, and a `start: warm` member
  that trains from random weights there. Neither are the ordinary loop and the audit's fine-tunes. The log says
  `Weight decay 0.01 (...)` before each decayed training of rank 0.

### Measured (offline, 29 November 2026)

Members' sets were scored as the pilot scores them (`pilot_errors`, `choose_by_pilot`, `combine_candidate`, each
member's own 100 pilot points evaluated with the true likelihood) on networks trained again on the training sets of
network-truth and analytic runs, whose exact posterior draws give the true error. The simulated pilot errors of a
comb run's own members agree with the ones the run logged (0.051 against 0.055, 2.07 against 2.06).

- The pilot keeps the best member of a set in nearly every set: the rank correlation of its scores with the true
  error over all 22-62 candidates of a data set is 0.87 to 1.00, and 0.48 to 0.57 only where every member is
  unresolved and alike.
- Single trainings from random weights, error at exact draws (work against a default training): the held rate (H)
  resolves a 10-peak comb at its threshold in 8 of 8 seeds (default 1 of 16) at 1.06; with the prior box's input
  scale (H+P) a 20-peak comb at 108 000 boost points in 8 of 8 (the run's own members 0 of 5; the run resolved it at
  147 000) at 1.01. Without the hold neither input scale finds a comb (at most 2 of 8). No domain and the all-rows
  output scale halve the error on a 31-parameter ridge but are 1.4 and 8 times worse on a 16-parameter twin and 2.1-2.2
  times on a 22-parameter axion truth.
- Sets of the warm member and four others, the network (the average where the check uses it) against today's warm +
  four default members: the four settings above give 0.99 (ridge), 1.00 (twin), 0.88 (44-parameter Euclid truth),
  0.98 (axion), 0.81 (10-peak comb) and 0.05 (20-peak comb, resolved), with the slowest member at 1.03-1.11 of a
  default training on the smooth likelihoods (today 1.02-1.08) and 1.18 at the 10-peak comb (today 1.68, its
  resolving member). Four members holding the rate for 300 epochs with the prior-box scale do better on smooth
  likelihoods (Euclid 0.82, axion 0.79) at 1.2-1.7 times the slowest member's work.
- The warm chain with weight decay (replays of eight runs' boosts with the decay switched on at a late network): 0.01
  gave 0.61-1.01 of the undecayed chain at the last network, 0.1 gained on the Euclid truth, a Gaussian and the axion
  (0.20-0.70) and lost on the ridge and the twin (1.43 and 4.6), and from random weights 0.1 or more found no comb (0 of
  32; 0.01 12 of 16 against 11 of 16 without decay).

### On real likelihoods (1 December 2026)

Seven real runs were branched at their first network trained on boost points and continued to their last with the
list above (6 members, pilot 100; ClientCluster's `analysis/queue_confirmation_runs.sh`): the CLOE 44-parameter
LambdaCDM and LambdaCDM + m_nu runs, the 49-parameter Planck run, SInu + DRMD on PDP+, two axion monodromy parts of
omega and DUNE + NSI, beside branches with the runs' own settings on the same commit (control). The error of each
network at its boost's own points, against the control's at equal true evaluations, after the first network: 0.86-0.92
on the 49-parameter run, 0.93-0.98 on CLOE m_nu, 0.95-1.05 on CLOE LambdaCDM, about 1 on the axion parts (whose comb
every arm resolved at the same network as the run) and 0.9-1.2 on DUNE. At the first network, which trains from random
weights, the best of six gave 0.4-0.6 of the control's error. An iteration took 1.3-1.7 times the control's beyond
the slower partition the members ran on, since they wait for members from random weights (600-800 epochs against
about 401 for the warm one), where the control trained once.

One training per network with `weight_decay: 0.01` (the runs' settings otherwise) gave 0.87-0.97 of the control's
error on CLOE LambdaCDM (networks 7-23), CLOE m_nu (10-21) and the 49-parameter run (13-21), 0.89-0.96 at the last
networks, at the same time per iteration and the same true evaluations, with no loss growing over the run. Its first
network, decayed from random weights after the background fit, had 11 times the control's error on CLOE LambdaCDM before
the warm chain recovered at the next: hence decay of warm-started trainings only. With 15-20% fewer boost evaluations
for the same error (the error falls as the inverse square root of the posterior points), this is the default since
1 December 2026.

### In branch runs (30 November 2026)

Seven of those runs were branched early in their boosts and continued with 6 members and a pilot of 100 points, in
three arms: the members as before (control), the list R, H, H+P, SA, R with `random_start_weights: last` and
`member_epochs_limit: 2.0` (settings), and the same with `weight_decay: 0.01`, the two held members at 0 and the fifth
member `{start: warm, weight_decay: 0.1}` (decay). The error at exact posterior draws at the last network all arms
reached, against the control:

| run (networks) | control | settings | decay | comb first resolved (control / settings / decay) |
|---|---|---|---|---|
| Euclid truth, 44 parameters (14-30) | 0.223 | 0.95 | 0.88 | - |
| ridge, 31 (9-26) | 0.0091 | 1.02 | 0.64 | - |
| twin, 16 (6-23) | 0.031 | 1.08 | 1.24 | - |
| axion truth, 22 (8-19) | 0.126 | 1.03 | 0.85 | - |
| 10-peak comb (3-12) | 0.0092 | 1.07 | 0.57 | 7 / 6 / 7 |
| 15-peak comb (12-24) | 0.0087 | 0.62 | 0.44 | 20 / 14 / 16 |
| 20-peak comb (30-43) | 0.845 | 0.0045 | 0.0045 | none by 44 / 33 / 32 (the run: 50) |

- The member that resolves a comb is H+P; the pilot kept it at the resolving networks, and the warm chain kept the
  comb from then on. On smooth likelihoods the settings arm is within the jitter between networks of the control; the
  pilot once kept a slightly worse member (Euclid network 28, 0.31 against 0.23 for one network).
- The mean time per iteration of the settings arm was within -5% and +8% of the control's (the +8% the 20-peak comb
  once resolved).
- Against the settings arm, decay gave 0.53-0.92 on the Euclid truth, the ridge, the axion truth and the 10- and
  15-peak combs, but 1.15 on the twin, growing since network 12, where rank 0 with 0.01 was kept at 17 of 18
  networks. The replays, which switched decay on at network 30, had found 1.00 there. Hence the list above: rank 0
  without decay, and a decayed warm member that the pilot keeps only where it is more than 20% better (it orders the two
  warm members right at 17 of 17 twin networks).

## Why several trainings

A training ends in one of two states: it resolves the fine structure of the likelihood or it stays
on a plateau where that structure is smoothed out, and the random start decides which. Retrained on
the saved training sets of the H0WC run above, every training sat on the same plateau at epoch 100;
on the training set of network 13 one random start in three left it, on that of network 14 two in
three, with an error at posterior points none had seen of 0.6-1.0 against 3.9-4.0 for the others. A
longer or more patient learning-rate schedule did not help: it memorised the training set. The
validation loss separated the two states (2-3e-4 against 1.2-1.3e-3). A warm start keeps the state
it inherits, so a network that smoothed the structure passes it on; warm starts are nevertheless
better on almost every likelihood tested, which is why rank 0 keeps its warm start and the extra
members start from random weights. With a chance p of resolving per start, K starts miss with
probability (1 - p)^K: 0.20 for p = 1/3 and K = 4.

When the training set has too few points where the true posterior lies, no start resolves the
structure (none of 8 on that run's network 11); selection cannot help there, and more data can (with
10 000 points from the final posterior added, both starts did).

## Cost

The members train while rank 0 trains its own, so an iteration's training takes as long as the
slowest of them (the schedules end at different epochs). Each member uses `member_threads` cores
and its own memory (the training set, about 10 MB for 100 000 points of 23 parameters, and its
network). On the two axion runs above (96 ranks, 12 members at 8 threads) an epoch took as long per
training point as in the continuation with one training from random weights (H0WC) or 5% longer
(PDP+): the members hardly slowed each other down. The training took 26% (H0WC, networks 9-17) and
35% (PDP+, 9-15) longer than there, and the iteration (training, pilot, audit and a boost of
10 000) 15% and 20% longer. The training sets were 2-8% larger (the pilot's points), and the slowest
member trained on average 14% (H0WC) and 15% (PDP+) more epochs than the median member of the same
training, 57% more at H0WC network 12, where a member that resolved the structure trained longest.
The pilot's 1200 true evaluations took 250 s (H0WC) and 100 s (PDP+), against 1950 s and 790 s for a
boost of 10 000. The warm-started continuations are no reference for the time: their steps were
faster per point than in either of the other two.

This holds while every member has cores of its own: at most 1 + (cores - rank 0's threads) /
`member_threads` members, 12 on two 48-core nodes at 8 threads and 6 on one. With more, the
members share cores, or the ones left over train on rank 0 one after another, and the training
takes several times as long. The log then has a warning after the members' line
(`members.oversubscription`), which takes the run's cores as its ranks (one core per rank, as a
cluster job usually starts them) or the cores of rank 0's node if those are more. Replayed on the
first five choices of the two runs, 6 members (the warm one and every set of 5 of the 11 others)
made the same decisions as 12, and the warm network with a false peak was rejected with 2: more
members help only where few trainings from random weights resolve the structure. With 6 the
slowest member would have trained 10-11% more epochs than the median on average and with 4 8%,
against 14-15% with 12: fewer members save little time while each has cores of its own.

With `members: 1` nothing is held out, no rank is asked and the run is as before, bit for bit
(tests/mpi_members_smoke.py).

## On GPUs

```yaml
training:
  member_device: auto     # a GPU when the member's process sees one, else the CPU; cpu; gpu (stop without one)
```

Only rank 0 and the ranks that train members run TensorFlow (`utils/devices.py`); with
`acquisition.audit.search_ranks` the other ranks do too, on the CPU, for the audit's searches. Each of the former takes
one GPU of its node, the TensorFlow processes of a node in turn over its GPUs, with memory growth on.
The turn is a process's place among the node's TensorFlow processes, not among all its ranks: the
member ranks are spread at an even stride (8, 16, ..., 88 of 96), and by the rank on the node every
one of them took GPU 0 of two. Without
it, the first TensorFlow process on a GPU reserves nearly all of its memory, and the members started
after it there fail. Every other rank hides the GPUs from itself before the likelihood is built
(`CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` empty), so that a likelihood code importing
TensorFlow or JAX takes none; the launcher (`hpc/submit_client.sh`) no longer does it, and a run
started with a plain `mpirun` behaves the same.

`training.member_device` decides for the members. With `auto`, the default, a member trains on a GPU
when its process sees one and on the CPU otherwise; `cpu` keeps the members on the CPU; `gpu` stops
a member that sees no GPU (it fails and is never kept). Rank 0 uses a GPU whenever it sees one.
On a GPU, `member_threads` are the CPU threads of what TensorFlow keeps on the CPU, and the
oversubscription warning counts only the members left over for rank 0.

The log says where rank 0 trains (`TensorFlow on rank 0: GPU 0 (...)` or `CPU`) and, after each
training, where every member did (`members trained on: 0-11 GPU 0 (...)`); `members_it_N.json`
records each member's `device`.

`tests/gpu_members_smoke.py` checks on a GPU node that rank 0 and the members train on the GPUs (both
GPUs of a node with two), that none fails, and that `member_device: cpu` keeps the members on the
CPU. `benchmarking/gpu_training.py` trains one network of a run again on a GPU with TF32
(TensorFlow's default on Ampere and newer GPUs, for every training there, rank 0's included), on a
GPU in full float32 and on the CPU, from the same random weights, and compares the times and the
errors at that network's boost points.

Measured on Grendel's NVIDIA L40S nodes (TensorFlow 2.19 with its CUDA wheels):

- **The members on one GPU.** Rank 0 and three members trained on the same GPU at once, and none
  failed; the pilot's chains ran on it too, and `member_device: cpu` kept the members on the CPU.
- **A network of the PDP+ axion run** (network 10, 61 610 training points, the run's full schedule,
  one seed). On the GPU in full float32 the training followed the CPU's exactly: the same 506 epochs,
  the same validation loss and the same errors at the 10 000 boost points (scatter 0.372), in 259 s
  against 1284 s on 8 CPU threads. With TF32 it took 242 s and ended elsewhere, as another seed would
  (scatter 0.345, inside the 0.29 to 0.59 of that network's twelve members). TF32 therefore stays as
  TensorFlow has it.
- **A node with two L40S.** With the GPU chosen by the rank on the node, every process took GPU 0
  (job 7030123). With the choice by the place among the TensorFlow processes, rank 0 and the three
  members took GPU 0, 1, 0, 1, the pilot ran on both and no member failed, and `member_device: cpu`
  kept the members on the CPU and rank 0 on its GPU (job 7030203).

Open: how many members share one GPU before they slow each other down (rank 0 and three members
shared one L40S, on a small network).

## Tests

`tests/test_members.py` (the ranks, the selection set, the choice, the settings, the phase's files,
one member trained; the pilot's score, choice, depth, starts, settings and saved points),
`tests/test_devices.py` (which ranks keep the GPUs, which GPU a process takes, TensorFlow's set-up
without a GPU) and `tests/mpi_members_smoke.py` (the loop on three ranks and on one, `members: 1`
against no key; the pilot on three ranks and on one, and a pilot run stopped after training and
continued; case 15, members with settings of their own). `tests/test_member_settings.py`: the held plateau rule
against Keras's own callback, `schedule_epochs`, the decay of the kernels only, the settings' validation, their cycle
and a member's schedule, the two rows of an input scale, members trained with settings of their own. On a GPU node:
`tests/gpu_members_smoke.py`.
