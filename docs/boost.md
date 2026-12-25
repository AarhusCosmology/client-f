# Boost: training points from the posterior itself

`acquisition.boost` turns an iteration's acquisition into a *boost*: instead of the tempered
batch, the new training points are posterior samples of the current network (T = 1), the same
number from every mode. It is meant for the end of a run, once the network is good, and above
all for posteriors with separated modes, whose relative weights the loop does not otherwise
get right. The single-mode case is the same step with one mode. Absent from the
configuration, there is no boost.

```yaml
acquisition:
  boost:
    n: 1000              # true evaluations per boost, shared equally among the modes found
    start_iteration: 15  # from this iteration on, every acquisition is a boost
```

```bash
mpirun -n 6 python client.py RUN_DIR -i 2    # a finished run, with the block added to its YAML: two boosts
```

## Two recommended settings

Which boost settings to use depends on how close the likelihood is to a Gaussian, that is, on
how well the quadratic background describes it (the evidence is below).

**Near-Gaussian likelihoods** (cosmological parameter estimation of the Planck kind: the LCDM
runs, the 49-parameter run, HiLLiK). The settings of the reference runs:

```yaml
acquisition:
  audit: {chain: true}       # the audit's defaults and, in the boosts, its chain search (docs/audit_optima.md)
  boost:
    n: 3000                  # posterior points per boost
    start_iteration: 30      # at the latest: with convergence.metric tempered_batch_scatter the
                             # boosts begin when the ordinary loop has converged
    boosts: 10
    density_filter: true
    pool_factor: 20
    background: quadratic
    region: 2.0
```

**Likelihoods known to be non-Gaussian** (oscillations, several modes, curved ridges: the axion
monodromy run, SINU). The settings of the axion run's pilot branch:

```yaml
acquisition:
  audit: {chain: true, tau: 5, posterior: 150}   # chain search, threshold 5, posterior pilot
  boost:
    n: 3000                  # in the axion run 10 000 per boost did better than 4000 for the same
                             # number of true calls
    start_iteration: 30
    boosts: 10
    density_filter: true
    pool_factor: 20
    background: quadratic
    region: 1.5
    region_quantile: 0.999   # the region's reach by a quantile, not the farthest point
    train_domain: 1.25       # train only near the posterior from the first boost on
    mixing: 0.1              # modes decided by measured mixing
    min_share: 0.005         # small groups of walkers reach the mixing test
    mode_depth: auto         # T * ndim / 2: leave out "modes" far below the posterior's
```

Both keep the last weights of a boost-phase training. The setting that decides between
them is the training domain ([its section](boost_background_region.md#the-training-domain-and-the-quantile-reach-17-october-2026-opt-in)).
With a near-Gaussian likelihood the quadratic background is close to exact, and the far points
of the tempered training set fix the network's curvature over a long lever arm; the domain
leaves them out (31% of the 49-parameter run's points) and the network's tails come out too
high. With an oscillating or multimodal likelihood the same far points set an output scale of
tens of thousands of log-units against features of a few, and without the domain the network
does not learn the features at all.

The evidence: each reference run was branched at its hand-over with the second set, everything
else unchanged (`hpc/analysis/branch_run.py --set`), and the error of each network at
its own boost points compared, network by network (S is the hand-over):

| run (parameters) | reference: S+1 / S+3 / S+6 / last | non-Gaussian settings: S+1 / S+3 / S+6 / last |
|---|---|---|
| 49-parameter (49) | 0.79 / 0.34 / 0.27 / 0.21 | 2.40 / 0.81 / 0.63 / 0.52 |
| HiLLiK (82) | 0.47 / 0.29 / 0.24 / 0.22 | 2.56 / 1.63 / 1.44 / 1.44 |
| SINU (16, two modes) | 0.084 / 0.064 / 0.072 / 0.044 | 0.059 / 0.046 / 0.039 / 0.040 |
| ridge (31, analytic) | 0.059 / 0.037 / 0.021 / 0.017 | 0.144 / 0.037 / 0.023 / 0.018 |

(last: S+9, the last boost of a run, except HiLLiK's S+8, 18 October 2026.)

In the 49-parameter branch the error of its first network grew with the depth below the peak
(+7 on average 30 to 45 log-units down, where the reference's stayed near zero), and the branch
stayed 2.2 to 2.5 times the reference from S+3 on. HiLLiK's first branch network needed four
audit rounds for false maxima up to +39 far from any training point and the posterior pilot's
first fine-tune (mean excess +2.25); from S+5 on its error stayed at 1.4 to 1.5, six times the
reference's, with clean audits (highest maximum +0.3): a network less accurate everywhere near
the posterior, not one misled by false maxima. SINU's branch was better than its reference at
every network, the ridge's equal after one network. In the axion run (24
parameters, oscillations of a few log-units) the reference settings never learned the
oscillation: the networks' profile correlated with the truth's at +0.35 at best and the main
peak held 1.6 times an even share of the posterior; with the second set (10 000 points per
boost) the final error was 0.50, the correlation +0.88, and the main peak's mass within 6% of
the truth's by reweighting the boost points.

When in doubt, the first set: the reference runs of the table above all used it. The parts of the second
set other than the training domain and the narrower region (the audit's chain search and
posterior pilot, mixing, `min_share`, `mode_depth`, the quantile reach) did no harm in the
near-Gaussian branches, but they were changed together there and have not been tested one by one.

### What the training domain changes: the output scale (18 October 2026)

The domain changes three things at the first boost training: the points trained on, the points
the input normalisation is adapted to, and the output scale (the mean and standard deviation of
the residual targets, network minus quadratic background). The far design points dominate the
last: on the 49-parameter run the residual's standard deviation is 4651 log-units with every
point and 47 inside the domain. Each run's first boost network was retrained from
random weights, on the same training set, with these chosen separately (no true call). Errors
are network minus truth, rms: near the posterior at the reference run's last boost points (the
axion run: its pilot's boost 17), and on the training's own held-out tenth within 50 log-units
of the best (the same rows for every variant: they all lie inside the domain).

| run (parameters) | no domain | domain, its own scale | domain, all-points scale | domain, all-points normalisation and scale |
|---|---|---|---|---|
| SINU (16) | | **0.058** (0.14) | 0.080 (0.19) | |
| axion (24) | 1.22 (1.49) | **0.37** (0.62) | 1.08 (1.27) | |
| ridge (31) | | 0.132 (0.18) | **0.083** (0.09) | |
| 49-parameter (49) | **0.62** (0.43) | 1.09 (0.81) | 0.70 (0.50) | 0.66 (0.46) |
| HiLLiK (82) | **0.49** (0.40) | 1.83 (1.78) | 1.27 (0.98) | 1.19 (0.99) |

(Near the posterior; in brackets near the best on the held-out rows. One seed each; the "domain,
its own scale" variant reproduces the confirmation branches' own first networks, 0.057 against
0.059 on SINU, 0.146 against 0.144 on the ridge.)

The small output scale lets a network fit its training points much more closely (the axion
run's: 0.08 in-sample, 0.62 held out). That is what an oscillation of a few log-units needs, and
it is overfitting where the likelihood has no such structure and the points are sparse: the
harm grows with the number of parameters. On the 49-parameter run the output scale carries most
of the effect (the far points' information is not needed: 0.66 against 0.62); on HiLLiK, in 82
parameters, the far points' information matters as well (1.19 against 0.49).

In every row the variant with the lowest held-out error near the best is the best near the
posterior. A boost setting that trains the candidates at the first boost training and keeps
that one would choose between the two recommended settings from the run's own data. It is not
built: five likelihoods, one seed each.

### A region the networks miss: the axion run's low-omega corner (18 October 2026)

A long MCMC of a student's on the same likelihood (Planck TT, 24 parameters, 30 000 samples) puts
4.5% of the posterior at omega < 3 and 1.8% at omega < 2 and A_osc > 0.015, as high as the bulk
(about 10 log-units below its best), with n_s 3.3 sigma above the bulk's, omega_cdm 1.2 sigma and
ln A_s 0.6 sigma: at omega 1 to 2 the oscillation spans about one period of the observed range of
k and trades off against the tilt. Our likelihood agrees with his values there to 0.02 (105
points). The networks of the axion run's pilot branch,
minus the truth at his points (medians):

| his points | share | network 8 (hand-over) | 9 | 10 | 13 | 18 (last) |
|---|---|---|---|---|---|---|
| omega >= 5 | 94% | -6 | -1 | -1 | 0 | 0 |
| omega 2 to 3 | 0.9% | -14 | -4 | -5 | -4 | -4 |
| omega < 2, A_osc < 0.015 | 1.8% | -26 | -19 | -24 | -21 | -20 |
| omega < 2, A_osc 0.015 to 0.025 | 0.9% | -121 | -127 | -156 | -133 | -127 |
| omega < 2, A_osc > 0.025 | 0.8% | -235 | -258 | -281 | -233 | -219 |

Network 18's posterior has 0.5% at omega < 3. About 3.5% of the true posterior is therefore
missing from the run's results, and its evidence is low by about 0.04 in ln Z (its quoted error
is 0.16). Nothing that takes its cue from the network could have found it: at the hand-over the
training set had one point there within 30 log-units of the best; the boosts draw from the
network's posterior; network 18's region leaves out 83% of his corner points; the audit looks at
the network's maxima and the true check where the network puts mass; and the true (A_osc, omega)
profile, whose nodes start from the network's optima, ran out of calls there at delta chi2 34 to
356 against about 12 in his chain. A hotter boost does not reach it either: sampled at T = 3,
network 9 put 1 of its 256 000 chain rows in the corner (the network's deficit of 120 to 280 is
still a factor of e^-40 or less). An annealed start of the boosts (T = 3, 2, 1) helps where a
network is off by a few times T, not here.

True evaluations placed without the network did not bring it back either.
- **The profile.** A 2D profile continued along the amplitude from zero, with the profile setting
  `continuation` ([Continued rows](create_profiles_2d.md#continued-rows-continuation)), found the
  ridge on some of its rows.
- **Its points in the full-box run.** Added to that run's training set (`client.py augment`),
  they were learned themselves. The ridge's volume around them was not: the networks stayed 70 to
  160 too low there.

What found the corner is domain splitting ([combine.md](combine.md)). A run on ω in [1, 3] alone
found the ridge with its ordinary tempered loop, without any added points, and after one boost
matched the long MCMC there to 0.15 to 0.18 rms. Combined with the full-box run's network, it
reproduced the MCMC's posterior mass below ω = 3 to about 0.2 percentage points.

## Warm start is the default; random weights are an option (31 October 2026)

In the boosts each network starts from the previous one (`training.warm_start: true`, the
default) and keeps its last weights. This stays the
default. With `training.warm_start: false` each network starts from random weights and keeps its
last weights too (`training.random_start_weights`, below; until 23 December 2026 it kept the weights
with the lowest validation loss, as the runs in the table did). The quadratic
background and the training domain fitted at the first training with boost points are kept, and
the region is built as usual. Training takes about 1.5 times as long (52 against 35 minutes at
120 000 points).

A run can change to it at any network N, since the setting is not part of the run's identity: edit
the copy of the settings in the run's folder and continue with `-s N --rewind --retrain`, or do
the same in a branch of the run. The networks before N stay as they are.

Random weights are for a likelihood on which warm-started networks stop improving. Four
comparisons on real likelihoods, all with branches from the same network. *Boost points*: the
scatter of network minus truth at the boost points of the last two networks with such points, which
they had not seen. *Posterior*: the scatter at 500 posterior samples of the final network.

| likelihood | branch from network, final network | boost points, warm | boost points, random | posterior, warm | posterior, random |
|---|---|---|---|---|---|
| Axion monodromy, H0WC, omega in [5.5, 60] | 8, 21 | 1.25, 1.29 | 0.14, 0.13 | 1.21 | 0.10 |
| The same, omega in [1, 6.1] | 8, 16 | 0.14, 0.13 | 0.14, 0.14 | 0.08 | 0.12 |
| Axion monodromy, PDP+, omega in [2.5, 60] | 8, 16 | 0.21, 0.22 | 0.39, 0.35 | 0.18 | 0.36 |
| 49 parameters, near-Gaussian | 14, 22 | 0.22, 0.21 | 0.28, 1.2 | 0.21 | 0.30 |

Only the first likelihood gains, and there by a factor of ten. On the other three, random weights
end 1.4 to 2 times less accurate at posterior samples, and they vary more from one network to the
next: on the last likelihood network 21 scatters by 1.33 at posterior samples, is 1.59 too high on average
and leaves 119 effective points of 500, between 0.28 and 0.30 at its neighbours, so that a run stopped there
would have been poor. On those three the evidences agree within 0.2 (one BEST run each).

There is no automatic switch, since no signal measured so far separates the first case from the
others. A warm-started training whose validation loss is lowest in its first few epochs occurs in
the first likelihood, but also in the third, where warm starts work. The audits and the posterior
pilot were clean on the plateau at 1.3 in the first. What identifies the case is the scatter at
the boost points levelling off well above that of comparable runs; try a branch with random
weights from a few networks back and compare.

### Weights kept by a training from random weights (`training.random_start_weights`, 19 November 2026)

A training of the boost phase that starts from random weights keeps the weights at the end of its schedule
(`random_start_weights: last`, the default since 23 December 2026), as a warm-started training does. With `best` it
keeps the epoch of its lowest validation loss, as it did before and as the branches in the table above did. The
setting applies to `warm_start: false`, to the first training after the background is fitted and to the members
from random weights of `training.members`; the ordinary loop is unchanged. The log says "Random start: the last
weights are kept" when it acts.

The lowest validation loss is a poor guide to the error at the posterior. The first training of the boosts is the
case every run has: it starts from random weights with the design points in its set, and its validation loss is
then mostly the misfit of the held-out design points. That loss is flat and noisy from about epoch 100 on, while
the fit near the posterior keeps improving, so that its lowest value often falls early:

| training from random weights | best epoch | last weights | |
|---|---|---|---|
| first boost training of four real runs replayed on the runs' own points (Euclid with 44, 45 and 47 parameters, Planck with 49), two seeds each: scatter at the runs' true values | all 8 kept an epoch between 111 and 333 of 511 to 693: 1.17, 0.96; 0.94, 0.71; 1.53, 1.90; 0.75, 0.98 | 0.42, 0.42; 0.44, 0.37; 0.70, 0.78; 0.33, 0.35 | the runs' own first boost networks, which had kept their last or a late epoch: 0.39, 0.48, 0.77, 0.34 |
| the same replays continued through the runs' boosts, one seed each (the replays' warm-started trainings without the `training.weight_decay` the runs had) | 1.02 to 1.10 times the last-weights sequence at the second network, 1.01 to 1.10 at the third, 0.97 to 1.05 from the fifth on | | an early epoch is repaired by the next warm-started training |
| first boost networks of real runs with 49 parameters, at true values | 0.67 to 1.29 in the four runs that kept an epoch 192 to 230 of about 600 | 0.31, 0.34 in the two that kept their last epoch | of the 55 first boost trainings of the runs since 12 December 2026, 19 kept an epoch more than 50 before the end |
| the same replay on eight other real runs (15 to 82 parameters) | the last epoch, or one within a tenth of it | the same network | no difference |
| Euclid network truth (44 parameters), networks 18, 24, 35, two seeds each: scatter at posterior points | 2 of 6 kept epoch 159 or 79, twice the error | all 6 within 3-10% of the warm-started run | |
| analytic egg-box (22 parameters, a comb of 10 x 10 peaks in two that the networks had not resolved), network 7, two seeds: error along the 20 Gaussian directions | 0.29, 0.31 (epochs 131, 101) | 0.38, 0.53 (epochs 454, 488) | warm-started network 2.11 |

About four first boost trainings in ten kept an epoch well before the end. Where it fell in the first two fifths
of the schedule the network had two to four times the error of the last weights, and nearer the end it cost
little. With the last weights the second boost is drawn from the better network; the error of the last network is
unchanged, since the following warm-started trainings repair an early epoch. The replays keep the runs' own boost points, so what the better first network
does to the points drawn was not measured. The one case measured the other way is the egg-box: there the early
epoch had not yet fitted the unresolved comb as noise, which the warm-started network had done along the Gaussian
directions. For such a likelihood set `random_start_weights: best`, or give one member `best` in
`training.member_settings` and let the pilot choose.

## Optional posterior density filter

Set `density_filter: true` and optionally `pool_factor: 20` in the boost block to
filter against a balanced T=1 mode mixture using all existing genuine data. The
accepted split may differ between modes; `n` is an accepted-point request and
underfilled batches are not topped up. Filtered reports omit the unweighted true
mode-weight correction because selected rows are not posterior draws, and mark the
boost's corrected ln Z approximate ("The evidence", below). The default
is unfiltered. See [configuration, results and limitations](posterior_density_boost.md).

Keep audit enabled. The native loop can continue after an uncleared audit;
the analytic Gaussian study was stopped for precisely this reason. Monitor the
saved audit status before further acquisition; the loop does not gate on it.
The algorithm and weight-correction discussion below describe the default
unfiltered path.

## Optional quadratic background and region

`background: quadratic` and `region: 2.0` change what a boost run trains and where its chains
and audit look: a fixed quadratic under the network, one cold start, and the region the boost
points reach. Both are off by default. See
[boost_background_region.md](boost_background_region.md) for the layout, the measurements and
what is not established. That document's measurements are on analytic likelihoods; the first
runs with both keys on a real one, ΛCDM on Planck + DESI, are in
[boost_real_lcdm.md](boost_real_lcdm.md).

## Optional: the modes decided by measured mixing

`mixing: 0.1` replaces the fixed `barrier` of step 1 below by a test: maxima are grouped into
candidate basins with a low barrier, a free T = 1 chain of the boost's own length is run, and
two basins are one mode when that chain has forgotten which of them its walkers started in.
How high a barrier a chain crosses depends on the number of parameters (6 log-units with 16,
no longer 4 with 58, measured), and the straight path between two maxima of a curved mode can
dip far more than the chain has to. Off by default. `python client.py modes RUN_DIR` runs the
same analysis on any saved network. See [boost_modes_mixing.md](boost_modes_mixing.md).

## Why

The loop draws its batches from the network at the acquisition temperature T. In n dimensions
such a batch lies about T n / 2 log-units under the peak; the posterior lies n / 2 under it.
At T = 7 and 16 parameters a batch of 2000 puts about 7 points where the posterior is, and the
injected points are drawn at T as well. On the final SINU run (Planck + DESI DR2, 34 272
training points at iteration 15) 226 points lay within 15 log-units of the peak; 153 of them
came from the profile stage and lie on one curve. The loss scale stayed at c = 19.2 log-units,
and the final validation loss corresponds to an error of about 0.6 log-units in the core,
which is what is measured there.

The network's level in the core of a mode is therefore an extrapolation from the shell around
it. For one mode a constant offset changes nothing. For modes that a chain cannot travel
between, it sets their weights.

Write L for the true likelihood, f for the network's log-likelihood, R_k for the region of
mode k, and D = log L - f. The evidence of mode k is

    Z_k = integral over R_k of L,        Zhat_k = integral over R_k of exp(f)    (the network's),

and, with q_k the network's posterior restricted to R_k (density exp(f) / Zhat_k),

    Z_k = Zhat_k <exp(D)>_{q_k}.                                                  (1)

The weight of mode k is Z_k / sum_j Z_j. So the odds of two modes under the network are wrong
by the factor exp(delta), delta being the difference between the two modes of
log <exp(D)>: a difference of the network's error between the two cores. On six good SINU
networks |delta| was 0.03 to 0.81:

| network | strong-mode weight, network | bias between modes, delta | weight by (1) |
|---|---|---|---|
| final run, iteration 15 | 12.7% | +0.81 | 24.7% |
| long training on every iteration, iteration 10 | 38.1% | -0.59 | 25.5% |
| iteration 15 trained once more on the same data | 35.7% | -0.60 | 23.3% |
| the same plus 586 posterior points | 20.3% | +0.31 | 25.8% |
| the same plus 2903 posterior points | 23.2% | -0.03 | 22.8% |
| the same plus 2903, loss scale c = 8 | 23.9% | +0.16 | 26.8% |

Three things follow from the table. The networks disagree by a factor of three and one more
training on identical data moved the weight from 12.7% to 35.7%: the existing data do not pin
the weights down. Identity (1), with 300 true values per mode, brings all six to 24.8% with a
spread of 1.5 points. And true values at posterior samples, added to the training set, remove
the bias itself. The boost does both of the last two in one step.

## What a boost iteration does

1. **Modes** (`sampling/modes.py`; no true calls). An ensemble started on the iteration's
   tempered chain is cooled to T = 1 through a ladder of temperatures. Every walker then climbs
   to its local maximum (projected gradient ascent, by default in coordinates whitened by the
   walkers' own spread: [below](#how-the-walkers-climb)). Two maxima belong to the same
   mode when the straight path between them never dips more than `barrier` log-units (default
   4, a Delta chi^2 of 8) below the lower of the two; the connected groups are the modes, and a
   walker belongs to the mode of its maximum. Groups with less than `min_share` of the walkers
   are left out, as is a climb that ended more than `barrier` under a maximum it is joined to
   (it stalled on a slope or a saddle). Both are counted in the log.

   The maxima are compared, not the walkers. A T = 1 walker sits about n / 2 log-units under its
   peak, so the path between two walkers of different modes need not dip below them at all; and
   a walker stranded on the barrier is joined to both sides.
2. **Samples.** Each mode gets its own T = 1 chain, started on its walkers and confined to its
   region R_k: the points for which the mode's Gaussian, fitted to its T = 1 walkers, is the
   nearest (Mahalanobis distance plus log-determinant). Between separated modes that boundary
   runs through the barrier, where there is no posterior to speak of.
3. **Points.** `n` divided equally among the modes (the first modes get the remainder), drawn
   at random from those chains, are evaluated with the true likelihood and join the training
   set as a batch does. A boost iteration has no tempered batch and no injection: its true
   calls are the `n` asked for. The split is equal whatever the weights, so that each
   <exp(D)> in (1) is known equally well, and because the mode the network under-rates is the
   one a proportional split would starve.
4. **Weights.** Zhat_k comes from bridge sampling (Meng and Wong) between the mode's chain and
   a Gaussian mixture g fitted to the walkers of one half of it, widened by 1.3 in variance and
   cut to R_k: with l = exp(f) / g, N1 samples x of the other half's walkers and N2 draws y of
   g, s1 = N1 / (N1 + N2) and s2 = N2 / (N1 + N2), it is the fixed point of

       Zhat = [ (1/N2) sum_y l(y) / (s1 l(y) + s2 Zhat) ] / [ (1/N1) sum_x 1 / (s1 l(x) + s2 Zhat) ].

   The log reports the weights Zhat_k / sum Zhat as the network has them, the spread of
   log Zhat_k over three halvings of the walkers, and the efficiency of g as an importance
   proposal. With `bridge_split: ensembles` the halves are halves of the chain's independent
   ensembles instead (below).

   The x must be points g was not fitted to. A mixture lies higher at the points it was fitted
   to than at other draws of the posterior, so that l(x) is too small there and Zhat too low.
   Until 21 November 2026 the two halves were random rows of the chain, and a walker's
   successive stored rows are nearly the same point when its autocorrelation time spans many
   of them. On two 44-parameter Euclid networks (512 walkers, 10 000 steps, thin 20: 256 000
   rows, an autocorrelation time of 675 steps, some 7600 independent rows) random rows gave
   ln Zhat 0.27 and 0.26 below halves by walker, halves by time and importance sampling with
   the widened mixture, which agreed to 0.01, with a spread over the repeats of 0.01. On AR(1)
   chains in 16 parameters (`tests/test_bridge_split.py`; 64 walkers of 1000 rows, an
   autocorrelation time of 199 rows) random rows were 0.16 low over 20 seeds, halves by walker
   0.004 +- 0.019, and the spread of the walker halvings, 0.019 on average, is the scatter
   between the seeds. Network 32 of the physical Euclid run, its boost chain run again, now gives
   6.466 +- 0.011 over three calls, where random rows gave 6.194 on the same chain and the boost
   itself 6.168. Fitted to half the walkers, the mixture is a somewhat poorer proposal: its
   efficiency was 0.088 there against 0.114 with random rows, and 0.53 against 0.61 on 16-parameter
   chains of 64 walkers and 4000 steps.

   With each ln Zhat_k comes its standard error, `log_evidence_error` (4 December 2026), which the
   log gives after "+-". It is the first-order (delta-method) error of the mean over the halvings
   (Frühwirth-Schnatter 2004): ln Zhat − ln Z = δ ln mean(u) − δ ln mean(v), with
   u = l(y) / (s1 l(y) + s2 Zhat) at the draws y and v = 1 / (s1 l(x) + s2 Zhat) at the samples x,
   plus the noise of the share of the draws inside R_k. The draws are independent. Every walker of
   the chain is a chain of its own, so the scatter between the walkers of what each contributes to
   δ ln mean(v), summed over the halvings, holds the chain's noise with all of its autocorrelation,
   and no autocorrelation time is estimated. It costs nothing, draws no random number, and the
   estimate and the spread are those of before.

   The spread of the three halvings, `log_evidence_spread`, which the log gave after "+-" until
   then, is still written but is not an error: the halvings share the chain and its noise. On
   network 14 of the 44-parameter Euclid ΛCDM e2e run, 24 chains of a boost's settings (512
   walkers, 10 000 steps, an autocorrelation time of 1930 steps, so some five per walker), started
   on posterior states, gave ln Zhat that scatter by 0.0108 ± 0.0016 (0.0105 ± 0.0010 with the 8
   earlier chains and 20 segments of one long chain). Over those chains:

   | | in rms | 10-90% of the chains | ratio to the scatter |
   |---|---|---|---|
   | the error | 0.0097 | 0.0093-0.0103 | 0.93 |
   | the spread of the halvings | 0.0120 | 0.0038-0.0164 (one 0.0009, one 0.027) | 1.14 |
   | the spread / √3 | 0.0069 | 0.0022-0.0095 | 0.66 |
   | the bridge on 5 segments of the chain in time, their scatter / √5 | 0.0123 | 0.0068-0.0164 | 1.17 |

   Of the error, 0.0086 is the chain's and 0.0045 the draws'; the share of the draws inside the
   box (0.68) was added after these chains and adds 0.0014 in quadrature (0.0098). Segments in time are too short at
   five autocorrelation times per chain, and cost 38 s against 11 s for the bridge and 65 s for
   the chain. The error reads 5 to 10% low there and on AR(1) chains of independent walkers
   (`tests/test_bridge_error.py`; 44 parameters, 512 walkers of five autocorrelation times:
   0.0101 against 0.0107 ± 0.0010): the halvings' mixtures, each fitted to walkers that the other
   halvings bridge with, couple them a little beyond the walkers they share. The predicted
   variance of one halving was right to 3% (2.12 × 10⁻⁴ against 2.17 × 10⁻⁴); the covariance
   between two was 3.6 × 10⁻⁵ against 6.8 × 10⁻⁵ measured. On two 44-parameter Gaussians with the
   chain's covariance (80 chains each, the same settings), one cut by the box (P(box) = 0.77) and
   one narrowed to lie inside it, the error was 0.95 and 1.01 of the scatter (0.0064 against
   0.0067, 0.0056 against 0.0055), and the spread 1.33 and 1.54. Over 340 further chains of those
   two Gaussians (5 December 2026) the error was 1.05 ± 0.04 of the scatter, and over 140 of them
   the predicted covariance between two halvings, 6.4 × 10⁻⁶, agreed with the measured
   3.3 ± 4.4 × 10⁻⁶.

   Halves by walker are not quite independent either (4-5 December 2026). The stretch move ties a
   walker to its partners: over the boost's chains of the 44-parameter Gaussian (150 chains), the
   empirical second moments of two random halves of the walkers correlate by 0.024 ± 0.003, of
   independent chains by 0.002 ± 0.003; the means not at all. The mixture fitted to one half then
   sits a little high at the other's samples, and Zhat_k comes out low: by 0.0035 ± 0.0005 on the
   Gaussian inside the box (120 chains) and 0.0038 ± 0.0006 on the one the box cuts (80), against
   iid draws bridged with the same mixture by 0.0026 ± 0.0007; on network 14 by 0.007-0.009 ± 0.003,
   about its error, the autocorrelation there being longer and the mixture poorer.

   `bridge_split: ensembles` (opt-in, 5 December 2026) removes it. Each mode's chain runs as
   `bridge_ensembles` independent AIES ensembles (2 or 4; by default 4 where each keeps at least
   2 ndim of the `walkers`, else 2), whose walkers draw their partners in their own ensemble only
   (`AIESampler(groups=)`), for the same number of network calls; g is fitted to half of the
   ensembles and bridged with the others, each way in turn (4 halvings with two ensembles; with
   four, the three ways of pairing them, 6 halvings). No bias: −0.0003 ± 0.0005 and
   +0.0007 ± 0.0008 on the two Gaussians with two ensembles, +0.0001 ± 0.0008 and
   −0.0001 ± 0.0007 with four, and +0.0086 ± 0.0031 above the walker halving on network 14. The
   scatter is the walker halving's inside the box (0.0055 against 0.0056) and on network 14
   (0.0105 against 0.0106); on the Gaussian the box cuts it is 0.0075 with two ensembles and
   0.0062 with four, against 0.0056. Chains of one and of several ensembles take the same time,
   with the same acceptance and autocorrelation time (within 4%). The walker halving stays the
   default until the ensembles have run in a real boost.

   A halving and its mirror (g fitted to A and bridged with B, and fitted to B and bridged with A)
   share no walker, so the delta method gives them no covariance, but the second-order products of
   fit and sample fluctuations correlate them: by 0.14 ± 0.05 (two ensembles) and 0.15 ± 0.05
   (four) of a halving's variance over 140 chains of the two Gaussians. `log_evidence_error` adds
   0.15 of it for every pair of mirrors (`MIRROR_CORRELATION` in sampling/modes.py), about 12% on
   the error with two ensembles and 6% with four. The error is then 0.99 ± 0.06 of the scatter
   with both, against 0.88 and 0.93 without; the value is measured on Gaussians only, and four
   ensembles depend on it three times less than two. Halving the steps as well as the walkers
   (`bridge_log_evidence(..., split="time")`, no setting) removes only half of the bias, the
   coupling lasting long, and scatters 1.3 to 1.7 times more.

   Then (1) with the boost's true values gives the corrected weights, and the effective number
   of points behind each mean, (sum w)^2 / sum w^2 with w = exp(D).

   A point the likelihood refused, one that came back as −inf or with the run's refused
   value, is a point where the true posterior is zero: it has weight zero and stays in the
   denominator of its mode's mean, as in the true check (`hpc/analysis/true_check.py`), and the report counts
   it (`zero_density`, `refused`; the log says how many). A point without any value (NaN,
   +inf) is another matter: what its mode's mean would have been is not known, and one such
   point withholds the corrected weights of every mode: the report has
   `evidence_correction_valid: false`, `correction_withheld_reason` and the count (`failed`),
   and the log says so. Refused points are not dropped: dropping them and normalising the rest
   over-rates a mode with refused points. The pooled error of the boost is reported either
   way, with the points left out counted.

With one mode, steps 1 and 2 are a T = 1 chain and the boost is `n` posterior samples.

### A network without a mode

Step 1 can end with no mode: no group of cooled walkers reaches `min_share`. This is what a
network far from converged looks like, with a surface so rough that nearly every walker
climbs to a maximum of its own; it was met on a real likelihood whose boosts began while the
network was still some 15 log-units off at its tempered batch, two iterations after the
first boost. Such a network has no posterior to draw from. The iteration then acquires as an
ordinary one does (the tempered batch of `acquisition.n_append` points, and the injected points
if configured), which is what such a network needs, and says so:

```
Boost: 3000 posterior samples of the network (T = 1) in place of the tempered batch
   no group of the 512 cooled walkers reaches min_share (0.02): no mode found. The network is not ready for a boost: this iteration acquires as an ordinary one does instead
Selecting 3000 new samples from surrogate chain
```

The next iteration tries a boost again, with the network trained on those points.
`RUN/boost/fallback_it_N.json` records the iteration; it has no `boost_it_N` files, and its
error is reported as that of a tempered batch. In the boost phase a tempered chain runs
inside the region when one is configured, so the batch of such an iteration comes from
there. Any other error in a boost still stops the run.

A boost that falls back is a sign that the boosts began too early: read the error at the
tempered batch before `start_iteration` (README, convergence section) and the error at the
first boosts. Before 7 December 2026 it could also be the climb's fault (next section).

### How the walkers climb

Each cooled walker climbs with Adam for 600 steps, the step shrinking geometrically, and the
highest point it visits is its maximum. `climb: whitened` (the default since 7 December 2026)
climbs in coordinates whitened by the walkers' own mean and covariance, x = m + L v, with
steps from 0.3 to 1e-5 of their spread; after every step the point is put back into the box.
`climb: box` climbs in box units with steps from 0.01 to 1e-4 of the box, as before.

Adam scales each coordinate on its own. In box units that cannot follow a posterior whose
widths differ by orders of magnitude along directions that are not the box's axes, and a climb
that has not reached its maximum is left out of the modes when it ends more than `barrier`
below a maximum it is joined to. Measured on the twisted Gaussians of the dimension-scaling
study (widths 0.1 to 10 along random directions, box ±10 marginal sd), climbing from 512 exact
posterior draws on the exact likelihood:

| parameters | start below the maximum (median) | box units: median below, Gaussian / 2 pairs / every pair | box units: within 4 of 512 | whitened: largest below |
|---|---|---|---|---|
| 10 | 4.6 | 0.04 / 0.04 / 0.40 | 512 / 512 / 502 | 0.02 |
| 20 | 9.5 | 0.43 / 1.9 / 2.0 | 512 / 409 / 427 | 0.03 |
| 40 | 19.3 | 1.5 / 16.0 / 12.2 | 507 / 3 / 1 | 0.13 |
| 44 (3 pairs, CLOE-like) | 21.6 | 5.1 | 202 | 2e-8 |
| 80 | 39.2 | 4.3 / 4.4 / 38 | 213 / 207 / 0 | 2.9 |
| 160 | 79.2 | 6.3 / 25 / 72 | 38 / 10 / 0 | 4e-4 |

Whitened, all 512 climbs end within the barrier in every case, the median within 1e-7 of the
maximum; the largest miss, 2.9, is one walker at 80 parameters with two pairs. ("Every pair":
each pair twisted at b = 0.5, family F2 of the study; the CLOE-like case has 3 pairs at b = 0.6. Every
pair twisted with the realistic total spread, family F3, gives medians of 0.17, 0.67, 5.1, 13.6
and 13.9 in box units at 10 to 160 parameters.)

The cooled walkers of a real boost start lower still. The runs of that study (CLiENT before this
change) dropped 400 to 500 of their 512 walkers at every boost with 40 parameters, the plain
Gaussian included, and the two twisted runs with 40 parameters found no mode in 17 of their 30
boost iterations. From the same exact draws on four of those runs' networks the whitened climbs
kept all 512 walkers in one mode, each within 0.01 of the top, where the box-unit climbs kept 0
to 32. Of the real likelihoods, Euclid CLOE in its physical box (±10 marginal Fisher sigma, 44
parameters) dropped 200 to 283 walkers at its boosts 2 to 5; with its nuisances whitened in the
likelihood, and on Planck, SIDR and the 31-parameter ridge, none or one.

The step sizes: 0.01 to 1e-4 in whitened units travel too little (a median 2 below the maximum
with 40 parameters and two pairs), 1 or 3 overshoot on the curved ridges, and 0.3 to 1e-5 also
brings walkers spread three times as widely as the posterior within the barrier (464 to 505 of
512 at 10 to 160 parameters). With fewer than 2 (ndim + 1) walkers there is no covariance to
whiten with, and the climb is in box units. The mixing test's climbs and the audit's chain search
(`cooled_peaks`) follow the same setting; the audit's own climbs from uniform points
(`training/audit.py`) are in box units either way. `info["climb"]` (`search.climb` in
`boost_it_N.json`) says which climb a boost used.

The next network is trained on the combined set in the ordinary way (warm start, ordinary
schedule, the audit if configured).

The weights are not taken from the tempered chain. Its split between the modes, reweighted or
cooled to T = 1, was wrong by about 0.2 in log-odds per network (six estimates of one number
spread by 0.21, although each walker crossed the barrier some fifty times); the per-mode
evidences bring that spread to 0.06, and three independent evaluations of one network gave
13.2%, 13.5% and 13.9%.

## Reading the report

```
Boost: 1000 posterior samples of the network (T = 1) in place of the tempered batch
   cooled 512 walkers from T = 7 through 4.3, 2.65, 1.63, 1 and climbed: 2 modes (barrier 4 log-units); 4 walkers in smaller groups left out
   mode 1: weight 86.5% (log evidence -5340.55 +- 0.06, proposal efficiency 0.44); 397 walkers; highest value -5293.81
   mode 2: weight 13.5% (log evidence -5342.41 +- 0.03, proposal efficiency 0.53); 111 walkers; highest value -5294.53
   1000 boost points: 500, 500 per mode
   mode 1: 500 true values; network minus truth +1.39 (sd 0.48), 406 effective points; weight 86.5% -> 74.6% with the true values
   mode 2: 500 true values; network minus truth +0.79 (sd 0.74), 235 effective points; weight 13.5% -> 25.4% with the true values
```

- **Effective points.** If D is roughly Gaussian with spread s, the relative error of
  <exp(D)> from N points is sqrt((exp(s^2) - 1) / N): 3% for s = 0.5 and N = 300, and growing
  fast beyond s of about 1. When the network is off by more than about a log-unit on its own
  samples a few points carry the average, the corrected weight is not to be trusted, and it
  tends to come out low for that mode. Three iteration-10 SINU networks, with spreads of 1.3 to 4.7, had
  2 to 63 effective points of 300 and corrected weights from 0.6% to 12%. The points are still
  training data, but the boost came early.
- **Proposal efficiency** of the mixture: near zero means the mode is far from a mixture of
  `components` Gaussians and its evidence is uncertain; so does a large spread of the log
  evidence.
- **Walkers** per mode are the tempered chain's split, not the weights.
- **Network minus truth** is the plain mean; the correction uses the mean of exp(D), which a
  larger spread raises.

### The error at the boost points, and when to stop

A boost's points are evaluated with the true likelihood, and the network that drew them had
not been trained on them. After the lines above every boost prints the network against the
truth over all its points, and from the second boost of a run on, the scatter of every boost
so far:

```
   network 4 at its boost points, which it had not seen: network minus truth rms 3.01 (mean +2.14, scatter 2.12, largest 9.76) at 300 points
   scatter at the boost points, boost by boost: 2.17, 23.9, 2.12
```

(the format, from a 16-parameter analytic test whose boosts were started after two
iterations on purpose; the middle value is the network that `background: quadratic` trains
from random weights at the first training with boost points). The same numbers are in `error` of
`RUN/boost/boost_it_N.json` and, as `held_out_*`, in the acquisition entries of the run's
`metrics.json`; `dataset.boost.boost_errors(RUN / "boost")` returns the scatter of every
boost of a run.

This is what there is to decide on whether another boost is worth its true calls. No
boost stops on it: the number of boosts is the `-i` of the run, its `max_iterations`, or
`acquisition.boost.boosts`. The convergence criterion of the ordinary loop
([tempered_convergence.md](tempered_convergence.md)) decides when the boosts begin and is
never applied to a boost.

- **Scatter, not rms.** A constant offset between network and truth changes no posterior of
  a single mode; the rms contains it and the scatter does not. With several modes the offset
  matters between them, and the per-mode lines and corrected weights above are what to read.
- **What a scatter s costs.** For a roughly Gaussian D the network's posterior and the true
  one differ by a Kullback-Leibler divergence of about s^2 / 2, and reweighting N samples of
  the network to the truth leaves about N exp(-s^2) effective ones: 78% for s = 0.5, 37% for
  s = 1, 2% for s = 2. The largest error says whether a few points carry more than that.
- **When it stops falling.** The scatter of boost N belongs to network N, which was trained
  with the boosts before it. A sequence that has levelled off says that further boosts of
  this size no longer change the network where its posterior is.
- **With the density filter** the points are the posterior samples the training set was short
  of, not a posterior draw, so the per-mode correction is withheld (above) while this error is
  still reported: it is the network's error at the points chosen, which lean towards where the
  training set is thin. For the error at plain posterior samples evaluate the truth at a draw
  of a finished network's chain (`hpc/analysis/true_check.py` does this on a cluster).
- A point the likelihood could not evaluate is left out and counted (`... at 299 points, 1
  left out`), also when a launcher gave it a finite value to train on.

### The evidence

After the modes' lines every boost gives its evidence:

```
   ln Z of the network -168.6743 +- 0.0051; with the true values at the boost points -167.0331 +- 0.0149 (correction +1.6413 +- 0.0140); approximate, the points are density-filtered, not posterior draws
```

The first value is the network's, the sum of its modes' bridge evidences with the error of
that sum. The second uses the true values the boost computes anyway: with D = true minus
network,

    Z = sum_k Z_k <exp(D)>_k ,

the mean over mode k's points, a refused point counted with weight zero. Its error adds each
mode's bridge error and the standard error of ln <exp(D)>_k in quadrature. Both are in
`evidence` of `RUN/boost/boost_it_N.json` (`network`, `corrected` with `correction` and
`correction_error`, `error_unit`, `effective_fraction`, `false_fraction`, `reliable`, `points`, `approximate`, and `withheld`
with the reason when there is no corrected value: a point without a value, a mode without a
point, or every point refused).

**With clusters** (`acquisition.fast_slow.boost_k`, [fast_slow.md](fast_slow.md)) the points of a
boost come in groups that share their slow parameters, and the network's error is correlated
within a group: n points in clusters of k say less about the mean of exp(D) than n independent
points. The standard error of ln <exp(D)>_k is then taken over the clusters, the outer ones with
`outer.boost_k` (`error_unit: cluster`; `point` otherwise). With w = exp(D), m its mean over the
mode's n points and s_j the sum of w - m over cluster j of G,

    error of ln m = sqrt( G / (G - 1) sum_j s_j^2 ) / (n m) ,

which is std(w) / (m sqrt(n)), the error over the points, when every cluster is one point. A
refused point stays in its cluster with weight zero. The clusters need not be whole: the extras
of `acquisition.idle_points` that came back keep the cluster they were drawn in. The value
itself, `effective_fraction` and `false_fraction` are over the points, as without clusters, and
a boost without clusters gives the numbers it gave before.

Until 25 December 2026 the error was taken over the points in every boost. On the saved boosts
of 21 real runs with clusters of 4 and 8 (9 boosts each at most, the reliable ones from the
second on), the error of the correction over the clusters is 1.0 to 1.9 times the error over
the points (the median over a run's boosts; 2.0 and 2.8 would be clusters of 4 and 8 with one
error each). The bridge error is the larger part of the total in 16 of them, and the total
is 1.0 to 1.5 times what it was, above 1.1 in six runs. The values of ln Z are the same. On
Gaussian D with a share of its variance common to a cluster (boosts of 2000 and 6000 points,
clusters of 4 and 8, scatter 0.3 to 1.2, 1500 boosts each) the rms of the deviation from the
exact value over the error is 0.96 to 1.08 with the clusters as the unit, whatever the share,
and up to 2.2 and 3.0 over the points for clusters of 4 and 8; the fraction of effective points
does not depend on the share, so the rule below stands as it is.

A network's own ln Z is off by its mean error at the posterior, which is usually several
times its scatter there; the second value does not have that error. Measured on twisted
Gaussians of 10 to 40 parameters, whose ln Z is known exactly (`density_filter: true`,
boosts of 2000 points; 6 December 2026):

| Run | First boost: network, corrected | Later boosts: rms of network, of corrected | rms of (corrected - exact) / error |
|---|---|---|---|
| 10 parameters, Gaussian | -0.360, +0.006 | 0.0049, 0.0014 (17 boosts) | 0.82 |
| 10, two twisted pairs | -0.096, +0.014 | 0.0221, 0.0019 (18) | 0.76 |
| 10, every pair twisted | -0.295, -0.009 | 0.0476, 0.0025 (5) | 0.97 |
| 20, Gaussian | -0.588, -0.001 | 0.0023, 0.0013 (14) | 0.52 |
| 20, two twisted pairs | -0.578, -0.002 | 0.0490, 0.0030 (4) | 0.82 |
| 40, Gaussian | -1.648, -0.006 | 0.0131, 0.0048 (8) | 0.96 |

The corrected value is then as good as the bridge sampling, and its error is not too small.

**While the network is still far off** the mean of exp(D) rests on the few points where the
network is lowest against the truth: it reads low, and its error is too small. The report gives
the smallest fraction of effective points over the modes that carry the evidence
(`effective_fraction`, about exp(-s^2) for a scatter s), and below one half the value is not
`reliable` and the log says so. Of the 103 boosts of the twisted Gaussians, the 101 with at
least 72% effective points were within 0.015 of the exact ln Z (rms of the deviation over the
error 0.91); the first boosts of 10 parameters with every pair strongly twisted (9% effective,
scatter 0.79) and of 40 parameters with two twisted pairs (2%, scatter 0.94) read 0.20 and
0.54 low, three times their error. The network's own ln Z was 1.3 and 3.3 low there.
What is left is the bridge's: a boost's chain may hold only a few autocorrelation times at 40
or more parameters (`steps`), and the error given covers that only in part.

**Where a part of a mode of the network is false** the value is not `reliable` either. The
report gives the largest share, over the modes that carry the evidence, of points whose true
value lies more than 50 below the network, measured against the mode's median of true minus
network (`false_fraction`); points the likelihood refused are not counted. Above 1% the log
says so. It happened in one real boost (21 December 2026): a network of a 17-parameter
w0wa run had a maximum 1700 above the best true value at a corner of the prior, 4.8% of the
points of the real mode lay on its slope with true values thousands below the network, and
the corrected ln Z was 0.2 above the run's other boosts, ten times its error, with 90% of
the points effective. Of 2411 earlier boosts with at least half their points effective (279
runs on twisted Gaussians to 160 parameters, Euclid, axion, SIDR+DRMD, SInu, DUNE and CMB
likelihoods of 49 to 152 parameters) no other had more than 1% of a mode's points 50 below.
Three rules that look simpler were measured on the same boosts and are not used: a
correction above 0.5 in absolute value would have refused seven boosts that agree with their
runs (a network with a constant offset is corrected exactly), a bridge efficiency below
0.02 would have refused 107, since the efficiency falls with the number of parameters, and
refusing a boost in which a mode with at least 1% of the network's evidence has under 1% of
the corrected evidence would have refused five that agree with their runs (a false mode that
is well separated from the real ones does no harm to their evidence).

**With the density filter** the points are not posterior draws, and the identity holds only
for draws: the value is marked `approximate`. It is close where the network's error is
nearly the same over the posterior, which the table and the following check found. On three
44-parameter Euclid networks (whitened ΛCDM, +Σm_ν, w0waCDM+Σm_ν, boosts of 6000) the
correction from the filtered boost points minus the same from 500 independent posterior
samples of each network (`hpc/analysis/true_check.py`), weighted over boosts 5 to 10, was
+0.0010 ± 0.0035, +0.0073 ± 0.0064 and -0.0055 ± 0.0100. A network whose error has
structure in the posterior (a missed narrow mode, a comb) can make the two differ; for a
value that does not rest on this, use the true check's independent samples
(`hpc/analysis/evidence_summary.py`).

## Settings

| key | default | meaning |
|---|---|---|
| `n` | required | true evaluations per boost, shared equally among the modes |
| `start_iteration` | required | first iteration whose acquisition is a boost; with `convergence.metric: tempered_batch_scatter` and no `-i`, the latest one: the boosts begin when the ordinary loop has converged ([tempered_convergence.md](tempered_convergence.md)) |
| `boosts` | null | opt-in: the run ends after this many boosts (ignored when `-i` gives its length) |
| `barrier` | 4.0 | log-units; maxima joined by a straight path that dips less are one mode |
| `min_share` | 0.02 | a mode needs this share of the cooled walkers; with none, the iteration is an ordinary one |
| `walkers` | 512 | ensemble for the cooling and for each mode's chain |
| `cool_steps` | 2000 | steps at each temperature on the way down |
| `steps` | 10000 | steps of each mode's T = 1 chain, after a fifth more as burn-in |
| `components` | 6 | Gaussians in the mixture each mode's evidence is bridged to |
| `mixing` | null | opt-in, 0.1 tested: decide the modes by a free T = 1 chain; basins whose memory after `steps` is at most this are one mode ([boost_modes_mixing.md](boost_modes_mixing.md)) |
| `candidate_barrier` | 1.0 | with `mixing`: log-units; maxima joined by a path that dips less are one basin without a test |
| `mode_depth` | null | opt-in, log-units or `auto` (T * ndim / 2, T = `sampling.temperature`): a mode whose highest maximum lies more than this below the highest mode's is left out before its chain is run (below) |
| `balance_floor` | null | opt-in, a weight in (0, 1]: a mode lighter than this gets its equal share times its weight over the floor; heavier modes share equally, as without it (below) |
| `bridge_split` | `walkers` | opt-in `ensembles`: each mode's chain runs as independent AIES ensembles (the same network calls), and its bridge ln Z fits the mixture to half of them and bridges with the others; no bias from the walkers' coupling, which makes the walker halving read low by about one error on CLOE network 14 ("Weights", above) |
| `bridge_ensembles` | null | with `bridge_split: ensembles`, 2 or 4; null: 4 where each ensemble keeps at least 2 ndim of the `walkers` (up to 64 parameters with 512), else 2 |
| `sampler` | `aies` | opt-in `hmc` (prototype): each mode's T = 1 chain is the walkers as independent HMC chains on the network, with a dense mass matrix, step size and trajectory length tuned in a warm-up and the box's walls reflecting; the cooling and climbs stay AIES ([boost_hmc.md](boost_hmc.md)) |
| `hmc_iterations` | 500 | with `sampler: hmc`: iterations of each mode's chain, every one stored |
| `hmc_warmup` | 300 | with `sampler: hmc`: warm-up iterations before them |
| `climb` | `whitened` | how the cooled walkers climb to their maxima: in coordinates whitened by their own spread, or `box` (box units, as before 7 December 2026); also the mixing test's and the audit's chain search's climbs ([above](#how-the-walkers-climb)) |

`mode_depth`. Every mode gets the same number of points whatever its weight,
so a "mode" far down in the tail costs as much as the posterior. The first boost of a branch of
the axion run (24 parameters; mixing with `min_share` 0.005, before any region) found one 1030
log-units below the posterior's peak, with weight 0, in a corner where the likelihood refuses
every point: 1978 of its 4000 points were refused, and the network after it trained on half
the usual number. A mode that deep has no posterior weight to measure; T * ndim / 2 of the
ordinary loop (84 there) is a natural depth, and `mode_depth: auto` sets it. The info of the mode search lists what was left
out (`deep_modes`: walkers, highest maximum, depth); without the key it has no such entry.

`balance_floor`. With `min_share` 0.005, as in the setting for non-Gaussian
likelihoods, a group of three walkers can become a mode, and its equal share is then as large as
the posterior's. The posterior pilot cannot check such a mode: a 1% mode has one or two of its 150
walkers. In the H0WC axion run (22 parameters) network 8 found two modes of 1.3% and 1.1% (6 and 7
of 512 walkers) beside one of 97.6%; the density filter gave them 4164 and 4376 of the 10 000
points against 1460 for the posterior's mode, the network was 2.0 and 13.4 too high on average at
their points, and network 9, trained on them, was off by 3.5 at its own boost points (spread of
network minus truth) against 1.5 for network 7, before network 10 came back to 2.1. Over the 77 boosts with several modes in the cluster runs of October 2026, the modes
below 5% of the weight (0.8% together, in the median) received a median of 55% of the points.
`balance_floor: f` gives mode k the share min(w_k / f, 1) of an equal one, w_k its weight from
the evidences, scaled so that the largest is 1: modes at or above the floor share equally (the
rule above for modes whose weight the network may get wrong), a lighter one in proportion to its
weight. With 0.1 the two H0WC modes would have had 13% and 11% of an equal share; SINU's strong
mode (10.6% in its least favourable network) and the H0WC low-frequency run's second mode (9.5%
at its first boost, then about 30%) keep, or nearly keep, theirs. In the filtered boost the clouds of `select_posterior_boost` are cut to their
shares (the target is the mixture weighted by them); in the unfiltered one the counts are. Each
mode keeps at least one point. Without the key every mode has the equal share (`tests/test_boost.py`,
`tests/test_posterior_boost.py`), and the record has no
`share`; with it each mode's entry in `boost_it_N.json` has its `share`, and the log a line when a
share is below one.

Files: `RUN/boost/boost_it_N.csv` (the parameters, `loglkl`, the network's value `predicted`,
`mode`) and `boost_it_N.json` (the report, with each mode's peak, mean and spread). The points
are part of training set N+1, so a continued run needs nothing else.

A boost costs the master a cooling, a climb and one chain per mode (three minutes at 16
parameters with two modes), during which the MPI workers sleep, then `n` true evaluations.

## Test: SINU, Planck + DESI DR2

The finished run of 4 October (16 parameters, audit, injection, profile points; networks 0 to
15) was continued on a copy with `boost: {n: 1000, start_iteration: 15}` for two iterations.
The modes were found without naming a parameter: two, with the boundary at
log10 G_eff of about -2.67, and 500 points from each. No evaluation failed, and both audits after the
boosted trainings found no maximum above the threshold.

| | network 15 | network 16 (one boost) | network 17 (two boosts) |
|---|---|---|---|
| strong-mode weight, network | 13.5% | 20.7% | 23.4% |
| corrected by (1) with that boost's true values | 25.4% | 25.1% | |
| network minus truth on its own samples, weak / strong mode | +1.39 / +0.79 | +0.23 / +0.11 | |
| spread of that error, weak / strong | 0.48 / 0.74 | 0.36 / 0.62 | |
| effective points of 500, weak / strong | 406 / 235 | 442 / 320 | |
| posterior drift against the previous network | 0.116 | 0.048 | 0.043 |
| training points within 15 log-units of the peak, weak / strong | 141 / 85 | 634 / 573 | 1125 / 1065 |
| weight at log10 G_eff in [-5, -4.6] over that in [-4.2, -3.8] | 2.2 | 1.5 | 1.3 |

- The corrected weight is the same from both boosts, 25.4% and 25.1%, and agrees with the
  24.8% (spread 1.5 points) of the six networks above.
- The network's own weight moves to it: 13.5%, 20.7%, 23.4%.
- One boost removed most of the network's offset in the cores, from 1.4 and 0.8 log-units to
  0.2 and 0.1.
- The true profile is flat below log10 G_eff = -3.8, so the last row should be near 1.
- Network 16 had a small island on the barrier at the 99% level (0.3% of the weight between
  -2.8 and -2.0); it is gone in network 17 (0.1%). The boost puts no points between the modes.
- Each boost iteration took 40 to 45 minutes on a laptop with six ranks: 1000 true calls, 13
  minutes of training, and the loop's two tempered chains.

So a run can use the boost in two ways: take the corrected weights from one boost, or boost
two or three times until the network's own weights agree with them.

## What is not established

- The test above is one likelihood (SINU, 16 parameters, two modes), one seed, two boosts.
  The single-mode case has been run on a real likelihood, with the density filter, the
  background and the region: ΛCDM on Planck + DESI, five boosts, 0.06 log-units from the truth
  at posterior samples at the end ([boost_real_lcdm.md](boost_real_lcdm.md)).
- The weak mode is a plateau that runs to the lower bound of the box, so its weight depends
  on that bound. That is a property of the posterior, not of the method.
- The barrier test follows a straight line between maxima. Two regions joined only by a
  curved low path with no maximum along it would be reported as two modes. They would each get
  points, which does no harm, but their separate weights would then mean little. The opt-in
  `mixing` decides by a chain instead ([boost_modes_mixing.md](boost_modes_mixing.md)).
- The fixed `barrier` of 4 is not the same statement at every number of parameters: with 58 a
  chain of the default length no longer mixes across it (same document).
- A mode the network gives no weight to is not found: coverage still comes from the tempered
  acquisition, the audit and the profile stage. The axion run's low-omega corner is such a
  region, missed by every network of its run ([the section above](#a-region-the-networks-miss-the-axion-runs-low-omega-corner-18-october-2026)).
  Domain splitting ([combine.md](combine.md)) recovers such a region when the user knows where it is.
- The Gaussian mixture is a poor proposal for a mode far from Gaussian; the efficiency and the
  spread in the log say when. At many more than 16 parameters this has not been tried.
- The weights of a run's final posterior are not reported by the loop after its last
  iteration: `python client.py modes RUN_DIR` gives them for any saved network
  ([boost_modes_mixing.md](boost_modes_mixing.md)).
- When to boost is the user's choice (`start_iteration`). Nothing in the loop decides that the
  network is ready; the effective points say afterwards whether it was.
