# HMC for the modes' chains (opt-in, prototype)

`acquisition.boost.sampler: hmc` samples each mode's T = 1 chain of a boost with Hamiltonian Monte Carlo on the
network instead of the affine-invariant ensemble (AIES). The cooling from the tempered chain, the climbs, the
grouping of the maxima and the mixing test stay AIES. Without the key nothing changes.

```yaml
acquisition:
  boost:
    n: 20000
    start_iteration: 10
    sampler: hmc
    hmc_iterations: 500   # stored, every iteration: 500 x 512 walkers, as AIES's 10 000 steps thinned by 20
    hmc_warmup: 300       # step size, mass matrix and trajectory length
    hmc_max_blocks: 10    # blocks of hmc_iterations until the walkers have settled; 1: one block
    hmc_fallback_leapfrog: 64   # a mode whose warm-up needs more leapfrog steps per iteration is run by AIES; null: never
```

## Why

AIES's autocorrelation time grows with the dimension. On the twisted Gaussians of the dimension-scaling study
(exact draws, exact ln Z; 512 walkers, 6 December 2026) it was about 5.2 D^1.35 steps: 770 at 40, 1920 at 80 and
4840 at 160 parameters. The boost's 10 000 steps are then 5 autocorrelation times at 80 and 2 at 160 parameters, the
mixture the bridge fits to half of the walkers is fitted to a few independent points each, and the bridge ln Z
missed by 0.17 (80D) and 10 (160D), 8 and 20 times its reported error. The bridge itself is not at fault: on exact
independent draws, as many rows as the chain's, it was within its error at both dimensions.

The network is differentiable. HMC with the posterior's covariance as its inverse mass matrix needs a step size
that falls only as D^(-1/4), and with that matrix a near-Gaussian posterior is close to a standard normal, for
which a trajectory of about a quarter period gives a nearly independent draw.

## On real likelihoods AIES stays the default (8 December 2026)

On the networks of real runs, 21 to 24 parameters, HMC has not done better than AIES, and AIES remains the default.
Use HMC where AIES is known to fail, from about 80 parameters (the tests below).

- One network, sampled by each (the final networks of the published SIDR+DRMD and axion parts, against BEST and
  Nautilus):
  - On the SIDR+DRMD PDP+ high part's network 17, HMC was within BEST's seed noise in every parameter. AIES's
    10 000 steps were not: they misweighted weak and strong coupling, with shifts of 0.3 sd.
  - On the PDP+ + SH0ES high part, both were outside BEST's noise.
  - On the axion PDP+ low part (omega up to 200), HMC missed the tail at large A_osc: 0.1% of the draws above 0.03,
    against 8.5% from Nautilus, and ln Z about 0.2 below both Nautilus and AIES. Nothing in the chain's record, settling included, flags
    this.
- The boost loop, with true evaluations, branched from network-truth runs and run by each sampler, two repeats:
  - On the SIDR+DRMD truth, networks 19 to 21 were equally good. At network 21 the sd of network minus truth at exact
    draws was 0.202 and 0.218 with HMC, against 0.212 and 0.209 with AIES.
  - On the axion H0WC truth, the networks followed the same path up to network 11, the last one scored.
  - A boost iteration took 50 to 80 minutes with either sampler: training and the true evaluations dominate, so the
    faster chain saves nothing.

## What it does (`sampling/hmc.py`)

- The walkers are independent chains that share one step size, one trajectory length and one mass matrix, fixed
  after the warm-up. From then on nothing couples them, so the bridge's halves by walker share nothing (the
  stretch move couples AIES's walkers, which made the walker halving read low by about two thirds of its error;
  `bridge_split: ensembles` exists for that).
- The leapfrog runs in whitened coordinates, x = A y with A A^T the covariance: a dense mass matrix.
- The walls of the box reflect a trajectory: the position moves to the wall and the momentum's component along
  the wall's normal (in the whitened metric) is reversed. That keeps the leapfrog map reversible and volume
  preserving, so a posterior cut by the prior box is sampled correctly without rejections at the wall
  (`tests/test_hmc.py`: a Gaussian cut at -0.3 sd gives the truncated normal's mean and width to 0.01). Any other
  -inf (another mode's region) rejects the trajectory at its end.
- The warm-up:
  - the step size by dual averaging to a mean acceptance probability of 0.75 over the walkers (Hoffman and
    Gelman 2014);
  - the covariance re-estimated from every walker's positions over doubling windows, between a first tenth and
    a last fifth of the warm-up (Stan's scheme, pooled over the chains: 512 walkers give thousands of points per
    window);
  - the trajectory length T after every new metric and at the end, as the T that maximises the ChEES rate
    (Hoffman, Radul and Sountsov 2021: the change in squared distance from the walkers' centre, per gradient).
    ChEES is an average over the walkers, so one probe trajectory from every walker measures it for every
    length at once. The paper's stochastic-gradient (Adam) update of T drifted to 15-27 in whitened units on
    Gaussians, where about 0.6 is best: a Gaussian's ChEES is D sin^2 t, flat beyond its first peak.
- Every iteration jitters the trajectory, t = 2 h T with h from a van der Corput sequence; all walkers take
  ceil(t / step size) leapfrog steps, so the whole ensemble runs as one batched graph (XLA).
- The chain runs in blocks of `hmc_iterations` until the walkers have settled, at most `hmc_max_blocks`; only the
  last block is kept (next section).
- The cost of an iteration is its number of leapfrog steps, each one gradient at all walkers. The mode's record
  has `gradient_evaluations` (warm-up, probes and every block included), `leapfrog_per_iteration`, `step_size`,
  `trajectory_length`, `accept_prob`, the warm-up's probes, `max_tau` in iterations, and `settled`,
  `chain_iterations` and `settling` (the checks of every block); the boost's report has `settled` and
  `chain_iterations` for every mode.

## How long the chain runs (7 December 2026)

On batch 1's 160-parameter F2 network 10 (twisted Gaussian with quartic tails, a network from before the run's first
boost) the cooling left some walkers far out in the tails. 500 iterations did not bring all of them in: the sd of
ln L was 15.9 where the posterior's is 8.94, the worst width 37% too large, and ln Z 0.34 low against a 600 000-step
AIES reference. The chain's own record showed nothing (autocorrelation time 9.8 iterations, acceptance 0.74, no
walker stuck). With 3000 iterations HMC matched the reference (widths within 0.3%), as it did on the other six 80- and
160-parameter networks at either length. AIES with that run's own 300 000 steps was 1.97 low there.

So the chain checks itself. After the warm-up the walkers are independent chains, so in equilibrium their mean
log densities are independent draws of one distribution, whatever the autocorrelation time. Three checks of that
(`walker_settling`), on the log density of the block just run:

- **outlier:** the walker whose mean lies furthest from the walkers' median, in robust standard deviations of the
  means (1.4826 times their median absolute deviation). Settled below 10. A walker still out in a tail.
- **memory:** the correlation, across the walkers, between the means of the block's first and second halves.
  Settled below 5 / sqrt(walkers), 0.22 for 512. Walkers that keep their own level, as in a part of the mode the
  others do not reach.
- **drift:** the mean over the walkers of second-half minus first-half mean, in standard errors from the spread
  across the walkers. Settled within ±5. All walkers still moving together.

While any check fails, the walkers run another block and the earlier blocks become warm-up. After `hmc_max_blocks`
blocks the last one is used anyway and the log says that the walkers had not settled. The thresholds come from
synthetic equilibrium chains (200-500 iterations, 64 or 512 walkers, autocorrelation times up to 20, log densities
from a Gaussian to a one-parameter chi^2). There the outlier reached 7.3 with 512 walkers and 11 once with 64 walkers
of 10 independent draws each, the memory 0.15 (0.43 with 64 walkers), and the drift 3.3. A false alarm costs one
block.

## Modes that HMC gives up on (7 December 2026)

A mode's chain is confined to its region: the target is -inf where another mode's Gaussian is nearer. Only the box's
walls reflect, so a trajectory that ends in another region is rejected. In a region that is thin and curved no mass
matrix helps, and the step size collapses. On the axion truth branch's network 10 (22 parameters, from a boost that
stalled on Grendel) the mixing test kept four "modes" of 3 to 17 walkers next to the main one: their means within
about 1 sd of the main mode's, their widths 0.6 to 0.8 of its, together 0.5% of the evidence. Each is a sliver of
region beside the main mode. HMC took a step of 0.001 there, against 0.17 in the main mode, and 125 leapfrog steps per
iteration against 5. Each of those modes took 40 times the main mode's time, none settled, and with
`hmc_max_blocks: 10` each would have run 5000 iterations.

So the warm-up keeps count. When the iterations of a metric window, from the second window on (the first runs on
the starting metric), average more than `hmc_fallback_leapfrog` leapfrog steps (64), or the chain's own trajectory
would at the end of the warm-up, the warm-up stops and that mode's chain is run by AIES, as with `sampler: aies`.
The mode's record then has `sampler: aies` and `hmc_fallback` (the warm-up iteration, its mean leapfrog steps, the
step size, the gradients spent), the log says so, and the boost's info counts `hmc_fallbacks`. A sliver mode spends
about 75 warm-up iterations before the fallback. The modes of the 19 published networks (SIDR+DRMD and axion) needed
2 to 34 leapfrog steps per iteration, one of 0.5% of the evidence 92; the 160-parameter twisted networks 2 to 17.
The warm-up's record has `leapfrog_per_window`.

Rerun on that network 10 with the fallback and the branch's settings (500 iterations, up to 10 blocks; laptop, 2
threads): the mixing test kept the main mode and three slivers this time. The main mode stayed on HMC (step 0.18,
5.0 leapfrog steps per iteration in every window, settled after one block, 2 minutes). Each sliver fell back at warm-up
iteration 75 with 206 to 219 leapfrog steps per iteration, after about 17 000 gradients and 7.5 minutes, and AIES then
took under 3 minutes. The slivers hold 1.8% of the evidence; ln Z -2907.202 +- 0.009, against -2907.175 +- 0.014 from
the diagnostic run without the fallback (100 iterations, one block, five modes). The costliest mode of the published
networks, the main mode of the SIDR+DRMD PDP+ high part's network 17 (21 parameters, one mode), stays on HMC: 19.5,
26.8 and 34.5 leapfrog steps per iteration in its windows, settled in block 4, ln Z -6244.600 +- 0.013 (Nautilus
-6244.639).

On Grendel the two axion HMC branches were rerun with the fallback, with the stalled branches' settings and the mixing
rule as it was before 8 December. They no longer stalled. Over their first four boosts, 5 and 10 sliver modes fell back
to AIES.

These slivers came from a defect in the mixing test, fixed on 8 December (`docs/boost_modes_mixing.md`, "Placing the
positions"). The test had kept as separate modes basins that it had never measured. With the fix, the same network 10
gives one mode of 20 candidate basins. The fallback remains as a guard for a mode that HMC cannot sample cheaply.

## Test: twisted Gaussians with exact evidences (6 December 2026)

The boost's own sampling (`posterior_modes`) on exact likelihoods in place of a network: correlated Gaussians (F0),
every pair of directions twisted into a banana with a realistic total non-Gaussianity (F3), and a stress case with
a strong twist in every pair (F2), with exact draws and exact ln Z. 512 walkers; HMC 500 iterations after a warm-up
of 300 (as many stored rows as AIES's 10 000 steps). ln Z minus exact (reported error), the worst marginal width
(|variance ratio - 1|), and the chain's time on a 5 x 512 network (laptop, 4 threads; cooling and climbs, about 0.8
minutes at 160D, not included):

| D | F | AIES 10 000 steps | AIES, longer | HMC |
|---|---|---|---|---|
| 80 | 0 | -0.031 (0.019), 5%, 1.0 min | 50 000: -0.010 (0.008), 3%, 5.2 min | +0.001 (0.007), 2%, 0.3 min |
| 80 | 3 | -0.172 (0.021), 12%, 1.0 min | 50 000: -0.016 (0.009), 3%, 5.2 min | +0.001 (0.008), 1%, 0.5 min |
| 80 | 2 | -1.21 (0.09), 15%, 1.0 min | 50 000: +0.068 (0.044), 13%, 5.2 min | -0.015 (0.036), 2%, 0.8 min |
| 160 | 0 | -2.22 (0.66), 16%, 1.2 min | 100 000: -0.064 (0.023), 12%, 12 min | -0.021 (0.014), 2%, 0.3 min |
| 160 | 3 | -10.4 (0.50), 37%, 1.2 min | 200 000: -0.044 (0.018), 7%, 23 min | -0.001 (0.015), 2%, 0.5 min |
| 160 | 2 | -104 (0.73), 79%, 1.2 min | 100 000: -2.49 (0.37), 22%, 12 min | +0.043 (0.229), 2%, 1.4 min |

At 40 parameters both are within their errors. HMC's autocorrelation time was 3.5 to 7.3 iterations of 1.5 to 3
leapfrog steps, against 770 to 7140 AIES steps, and the bridge's mixture was as efficient on its chain as on
exact independent draws. At 160D F2 the error, 0.23, is the bridge's: its Gaussian mixture has an efficiency of
1e-4 there.

Walkers that the cooling leaves far out in a steep (quartic) tail reject every trajectory at the step size that
suits the bulk. On F2 that gave -2.96 (80D) and -20.4 (160D) before the warm-up moved them onto other walkers
(`_reseat`). After the warm-up no walker is moved; `stuck_walkers` in the mode's record counts those that hardly
moved in the chain.

## Test: trained networks (6 December 2026)

The same comparison on two trained 5 x 512 networks (one mode each), with `client.py modes --barrier-only`'s
sampling, three seeds per sampler, against a 200 000-step AIES chain (60 to 105 autocorrelation times). ln Z minus
that reference, the worst marginal width, and the mode's chain on a laptop with 4 threads:

| network | AIES 10 000 steps | HMC 500 iterations |
|---|---|---|
| Euclid CLOE ΛCDM, 44 parameters | +0.002, +0.000, -0.009 (error 0.010); 4-6%; 56-73 s | -0.005, +0.001, -0.013 (0.0055); 2%; 19-22 s |
| HiLLiK (Planck, ACT, SPT), 82 parameters | -0.104, -0.103, -0.055 (0.027); 7-9%; 66-95 s | +0.013, +0.012, -0.006 (0.009); 2%; 21-29 s |

At 82 parameters AIES's own autocorrelation estimate from its 10 000 steps was 800 steps, where the long chains
measured 3200: nothing in its record flags the shortfall except the bridge's mixture efficiency (0.001-0.003, against
0.035 with HMC). HMC behaved as on the analytic likelihoods (step 0.51, 1.5-2 leapfrog steps per iteration,
acceptance 0.74-0.77, no walker stuck).

## What is not established

- Above 82 parameters, no trained network has been tested yet.
- The 21- to 24-parameter real networks above include multimodal ones, but there HMC did no better than AIES.
- The tail missed on the axion low part is not understood, and no check in the chain flags it.
- The cooling and climbs are AIES: at 80 and 160D on F2 they need a larger `barrier` to find the mode, with either
  sampler.
- The timings are from a laptop.
