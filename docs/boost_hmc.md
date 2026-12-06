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
- The cost of an iteration is its number of leapfrog steps, each one gradient at all walkers. The mode's record
  has `gradient_evaluations` (warm-up and probes included), `leapfrog_per_iteration`, `step_size`,
  `trajectory_length`, `accept_prob`, the warm-up's probes, and `max_tau` in iterations.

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

- Two trained networks so far (44 and 82 parameters, one near-Gaussian mode each); none above 82 parameters and no
  multimodal network yet.
- The cooling and climbs are AIES: at 80 and 160D on F2 they need a larger `barrier` to find the mode, with either
  sampler.
- The timings are from a laptop.
