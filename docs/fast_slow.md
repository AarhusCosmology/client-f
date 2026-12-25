# Fast/slow clusters (`acquisition.fast_slow`)

Opt-in, and the setting we run cosmological likelihoods with since 13 December 2026: on real likelihoods of 16 to
152 parameters the runs with clusters reached their boosts earlier in wall time than the runs without ("On real
likelihoods" below; "Settings for a cosmological likelihood" gives the configuration).

## What it is for

In a real high-dimensional run a handful of parameters are cosmological and the rest are nuisance parameters of
the likelihoods. A true evaluation that repeats the cosmology just computed on its rank skips the Boltzmann code:
Cobaya reuses a component's result when its inputs are the very numbers of one of its last three calls. CLiENT's
batches never repeat a cosmology, so every true evaluation of a run is a full one.

With this setting a tempered batch is made of clusters: one point chosen as before, and k - 1 further points with
its slow coordinates and other fast coordinates. With rho the cost of such a repeat in units of a full
evaluation, a batch of M clusters costs M (1 + (k - 1) rho) full evaluations and holds M k points.

```yaml
acquisition:
  n_append: 4132          # clusters per batch: the points the density filter chooses
  fast_slow:
    k: 8                  # points per cluster, the filter's point included
    slow: auto            # or a list of parameter names
    steps: 150            # chain steps on the network between two members (default)
    cost_ratio: 0.05      # rho, for the log and the record only
    boost_k: 8            # optional: the boosts in clusters too (default: not)
    design_k: 8           # optional: the initial design in clusters too (default: not)
```

`slow: auto` takes the sampled parameters that reach a theory code, from Cobaya's own record of what each component
depends on (`Model.sampled_dependence`; wrapper `cobaya` only). With CAMB that includes the primordial parameters:
they keep the transfer functions, but the second stage of CAMB that they rerun was measured at half to two thirds
of a full evaluation, so they are slow for this purpose.

## What it does

1. The density filter chooses `n_append` points from the tempered chain, exactly as without the setting.
2. Each of them becomes the first member of a cluster. The other members keep its slow coordinates, bit for bit,
   and take their fast coordinates from the network's own tempered distribution at those slow coordinates: a Markov
   chain on the network in the fast coordinates only, `steps` steps between two members
   (`dataset/fast_slow.py`). Its proposal is a preconditioned Crank-Nicolson move about the conditional Gaussian
   of the tempered chain's mean and covariance; the acceptance test uses the ratio of the network's density to
   that Gaussian, so the members follow the network's distribution whatever the Gaussian is. The step size is tuned
   over the first `steps` steps and then held.
3. The batch of `n_append * k` points is evaluated with every cluster on one rank, its members one after the
   other, under both schedules (`utils/mpi_utils._split`): `chunked` cuts its slices between clusters, `static`
   makes a round of one cluster per rank. The members bypass the density filter.
4. The error of the network at the batch, which the convergence reads (`tempered_batch_scatter`), is taken at the
   clusters' first points only: the population it has always been taken over. The error at the other members is
   logged beside it and written, with the chain's acceptance and the cost, to `RUN/fast_slow/batch_it_N.json`.

Boost iterations and the design are clustered only with `boost_k` and `design_k` (next section); injected points
never.

## The boosts and the design (`boost_k`, `design_k`)

Both are off unless named, and each has its own cluster size.

* **`boost_k`.** A boost's `acquisition.boost.n` points become `n / boost_k` posterior points, drawn as before
  (the modes, the balance floor, the density filter), each the first of a cluster of `boost_k`. The other members
  come from the network's posterior at their first point's slow coordinates (T = 1), by the same chain as in a
  tempered batch, about the conditional Gaussian of their own mode's samples. The boost holds the same number of
  training points and costs `n / boost_k * (1 + (boost_k - 1) rho)` full evaluations. A member carries its first
  point's mode label; `RUN/boost/boost_it_N.csv` holds every point, a cluster's on consecutive rows, and
  `RUN/fast_slow/boost_it_N.json` the chains' mixing and the cost. A clustered boost gives no unweighted evidence
  correction (its points are not independent draws), as a filtered one gives none. Its ln Z with the true values is
  given, and the error of that correction is taken over the clusters, not over the points, since the network's
  error is correlated within a cluster: 1.0 to 1.9 times the error over the points in the real runs
  ([boost.md](boost.md), "The evidence").
* **`design_k`.** The design's `prior.n_samples` points (a multiple of `design_k`) keep their own fast coordinates,
  and each group of `design_k` takes its slow coordinates from a second design of `n_samples / design_k` points,
  drawn the same way. A Latin hypercube therefore stays one in every coordinate: a fast coordinate has one point
  in each of its `n_samples` strata, a slow one `design_k` points in each of its `n_samples / design_k`. The box
  is covered at the same constant density; what is coarser is the set of distinct cosmologies, whose spacing
  grows by `design_k ** (1 / number of slow parameters)` (1.4 for 8 and six parameters). In the whole box a
  cluster's members are no closer to each other than to other points of the design when most parameters are fast.

On a network stand-in of an 82-parameter likelihood the error of a boost network at nuisance-only neighbours of a
posterior point was as good as independent of the error at the point itself, which is what makes a member worth a
point of its own; on a 22-parameter likelihood with 12 nuisance parameters it was not (a cluster of 8 worth 2 to 3
points), and the real run of that likelihood took clusters of 4.

## What is measured

**The cost ratio** on the Grendel cluster (48 ranks, CAMB 2.0.4, 10 December 2026; all nuisance parameters moved,
cosmology held):

| run | full evaluation | repeat of the cosmology | rho |
|---|---|---|---|
| 152 parameters (Planck, ACT, SPT, DESI full shape, DES Y1, BICEP/Keck, lensing, supernovae) | 24.4 s | 1.14 s | 0.047 |
| 82 parameters (Planck, ACT, SPT) | 9.76 s | 1.19 s | 0.122 |

One likelihood (ACT, 0.7 to 1.0 s) is four fifths of a repeat in both. The repeat stays cheap with the cosmology
one, two or three evaluations back on the rank and is a full evaluation at four.

**What a member is worth**, at a fixed 11 000-point design with one tempered batch and one training from random
weights. These are not true values of a real likelihood: the truth is network 25 of the 82-parameter run standing
in for it (6 slow parameters), and on the second line an exact 80-parameter test function (5 slow). Error is the
scatter of network minus truth at fresh tempered points; N_eq is the number of independent points that gives the
same error.

| batch (each costs 5000 full evaluations at rho = 0.03) | error, 82 parameters | N_eq per point | error, 80 parameters | N_eq per point |
|---|---|---|---|---|
| 5000 independent points | 25.6 | 1 | 16.8 | 1 |
| 4854 x 2 | 16.4 | 1.00 | 12.2 | 0.97 |
| 4587 x 4 | 13.3 | 0.99 | 9.5 | 1.12 |
| 4132 x 8 | 11.0 | 1.00 | 7.6 | 1.06 |
| 3448 x 16 | 9.1 | 0.82 | | |
| 2591 x 32 | 7.9 | 0.75 | | |

Up to k = 8 a member was worth an independent point; beyond, less. Partial results (one to three seeds).

## On real likelihoods

Runs of December 2026 on the Grendel cluster, each against a run of the same likelihood without clusters. The
error is the scatter of network minus truth: at the first points of a tempered batch during the tempered loop
(the hand-over to the boosts wants two networks in a row below 8.4), at the boost points afterwards. Hours are
wall time since the start of the run; for the 82 and 152 parameters without the time in which batches waited for
held-up ranks (minutes at 82, about two hours in each run at 152).

| likelihood | clusters | with clusters | without |
|---|---|---|---|
| 82 parameters (Planck, ACT, SPT; 6 slow, CAMB, rho 0.12) | 8 in the tempered batches | hand-over after 5 tempered batches; the run 8.5 h on 48 ranks | about 15 batches; about 14.5 h |
| the same, with training batch 256 | 8 in every phase (`boost_k` 8, `design_k` 8) | 6.4 h; boost scatter 0.59, 0.31, 0.24 | |
| the same, and no injection | 8 in every phase | 5.2 h; final boost scatter 0.26 | |
| 152 parameters (rho 0.05; 7 slow), training batch 256 | 8 in every phase | hand-over after 7 tempered batches and 35 h; boost scatter 2.2 after 43 h, 0.20 at the sixth boost after 58 h; ln Z reliable from the second boost, -5734.00 to -5733.82 over five boosts with an error of 0.07 each | 26 at network 14 after 70 h, where the run reached its cap of tempered networks; boost scatter 7.6 after 76 h, 2.0 at the sixth and last boost after 97 h; no reliable ln Z (-5733.6 +- 0.3 on 0.1% effective points) |
| the same, and no injection | 8 in every phase | hand-over after 8 tempered batches and 32 h; boost scatter 2.1, 0.57, 0.34 (45 h); ln Z = -5733.95 +- 0.07 at the second boost, -5733.87 +- 0.06 at the third | |
| 22 parameters, a comb of narrow peaks in one slow parameter (axion monodromy; 10 slow, CLASS++, rho 0.0002) | 4 in every phase, 12 members | hand-over after network 3; comb resolved from the third boost; final boost scatter 0.09 after 21 h on 96 ranks, at about a quarter of the Boltzmann calls | final boost scatter 0.10 |

The runs of 13 December 2026 have the settings of the section above, and each repeats an earlier run of the same
likelihood, which had no clusters, the injection and training batch 128. Each run had ten boosts; the scatter and
the hours are those of the tenth boost, in both runs:

| likelihood | hand-over with clusters | earlier run | tenth boost with clusters | earlier run | ln Z with clusters |
|---|---|---|---|---|---|
| 49 parameters (Planck; 12 slow, CAMB; 48 ranks) | after 8 tempered networks, 4.5 h | 12 networks, 6.5 h | 0.14 after 11.2 h | 0.19 after 13.9 h | -15656.275 +- 0.011 |
| 47 parameters (Euclid CLOE; 9 slow, named by hand; 48 ranks) | 6 networks, 5.2 h | 7 networks, 6.1 h | 0.26 after 14.2 h | 0.33 after 23.1 h | 17.258 +- 0.017 |
| 24 parameters (SIDR + DRMD; 12 slow, CLASS++; 96 ranks) | 4 networks, 6.2 h | 7 networks, 10.8 h | 0.074 after 20.7 h | 0.11 after 41.6 h | -2932.427 +- 0.021 |
| 16 parameters, two modes (self-interacting neutrinos; 7 slow, CLASS++; 48 ranks) | 11 networks, 4.0 h | 21 networks, 8.2 h | 0.040 after 9.6 h | 0.040 after 14.4 h | -5341.531 +- 0.003 |
| 22 parameters (axion monodromy, as above, 96 ranks; a third of the earlier run's cosmologies per batch) | 5 networks, 2.2 h | 6 networks, 5.7 h | 0.11 after 17.4 h | 0.10 after 38.0 h | -2924.146 +- 0.015 |

At the tenth boost the runs with clusters were 1.25 to 2.2 times faster than the earlier runs, with an equal or
smaller scatter. One run each, and the three settings changed together. For Euclid CLOE a run with the same new
settings and no clusters handed over after 9 networks and 7.3 h, and its tenth boost had a scatter of 0.32 after
22.5 h, which is the earlier run's 0.33 after 23.1 h: there the gain is from the clusters and not from the other
two settings.

The evidence is the network's, corrected with the true likelihood at the points of the boost. For the 49
parameters and the two modes it agrees with the earlier runs (-15656.28; -5341.54, with the same shares of the two
modes). For the other three it is 0.08 to 0.13 higher than in the earlier runs, whose values are from an older
estimator that is biased low. The boosts of a run agree within their errors, with two exceptions which were not
looked into: the third boost of the two-mode run (-5341.585 +- 0.008, with 80% and 20% in the modes where the
other boosts have 75% and 25%) and the tenth boost of the Euclid run without clusters (17.194 +- 0.018, where the
five boosts before it average 17.250).

The two 152-parameter runs with clusters above were still in their boosts on 14 December 2026.

## Choosing k

A member costs rho of a full evaluation, and it costs training time like any point. With t the wall time of a
full evaluation per point (its seconds divided by the ranks) and tau the training time a point costs over the
trainings it enters, the effective ratio is rho' = (rho t + tau) / (t + tau), and the gain of a cluster of k over
k independent points is k / ((1 + (k - 1) r) (1 + (k - 1) rho')), r of about 0.01 being what members share.
On 48 ranks with evaluations of 8 to 21 s, rho' is 0.1 to 0.6 and k of about 8 is right; on a few cores the
evaluations dominate and k of 16 to 32 pays. The real runs took 8 at 82 and 152 parameters and 4 at 16 to 49, where
the nuisance parameters are fewer.

## Settings for a cosmological likelihood

The settings of the runs of 13 December 2026 (16 to 49 parameters; the 82- and 152-parameter runs had the same with
clusters of 8):

```yaml
prior:
  n_samples: 4000          # the design: 1000 cosmologies x design_k
  n_inject: 0              # no injection
acquisition:
  n_append: 3000           # cosmologies per tempered batch: about the number of points of a batch without clusters
  n_inject: 0
  fast_slow:
    k: 4
    slow: auto             # a list of names where the likelihood calls its Boltzmann code itself (below)
    boost_k: 4
    design_k: 4
training:
  batch_size: 256
```

* **Clusters in every phase.** `boost_k` and `design_k` beside `k`.
* **`n_append` is the number of cosmologies.** Keep about the number of points a tempered batch would have without
  clusters, so that the batch holds k times as many points at 1 + (k - 1) rho of its cost. The runs of 13 December
  kept the number; the 82- and 152-parameter runs, with clusters of 8, had 0.54 and 0.74 of it, chosen for a batch
  of equal cost. Three runs with a third of the number were stopped early and are no comparison.
* **No injection** (`prior.n_inject` and `acquisition.n_inject` 0, the default). With 82 parameters the run without
  it took 5.2 h compared with 6.4 h, with a final boost scatter of 0.26 compared with 0.24 and the same evidence.
  With 152 parameters the quadratic fit behind the injection took half an hour after the first batch and more than
  two hours after the sixth.
* **`training.batch_size: 256`.** With 152 parameters the trainings were almost twice as fast as with 128, and the
  scatter at the same number of training points slightly lower. With 82 the run needed one more tempered batch and
  was still an hour shorter. One run each.
* **Constant tempered batches.** `acquisition.n_append_step` (growing batches) stays an opt-in which no real run
  has tested.

**Where the likelihood calls its Boltzmann code itself** there is no theory block in the Cobaya file and
`slow: auto` finds no slow parameter: the setting stops the run. Name the slow parameters by hand, as the
parameters which the likelihood's own cache of the Boltzmann result is keyed on. Euclid's CLOE keeps the result of
its last cosmology, which is enough, since a cluster's members are evaluated one after the other on one rank. On
48 ranks a design of 750 cosmologies x 4 took 637 s where 3000 independent points took 2134 s, and a tempered batch
of 3000 clusters of 4 took 2194 s, the time of 3000 independent points.

## A block slower still (`outer`)

Opt-in, and not yet measured on a real run (18 December 2026). For a likelihood whose most expensive stage depends
on a few of the slow parameters only, and keeps its last result: CLASS++'s neutrino density matrices after a low
reheating depend on the reheating temperature alone (and the neutrino ordering, which a run fixes), cost about 180 s
on one core of the Grendel cluster where the rest of a cosmology costs 10 to 20 s, and CLASS++ keeps its last three
solves in the process. With `outer` a cluster becomes a cluster of clusters:

```yaml
acquisition:
  n_append: 384             # clusters of clusters: points the density filter chooses
  fast_slow:
    k: 4                    # points per cosmology
    slow: auto
    boost_k: 4
    design_k: 4
    outer:
      slow: [log10_T_RH]    # each must be one of the slow parameters
      k: 8                  # cosmologies per value of the outer parameters
      boost_k: 8            # optional, needs boost_k: the boosts in clusters of clusters too
      design_k: 8           # optional, needs design_k: the design as well
      cost_ratio: 0.06      # optional, for the log: a cosmology after the first, in full evaluations
```

* **A tempered batch.** Each of the `n_append` points the density filter chooses becomes `outer.k` cosmologies
  with its outer coordinates, bit for bit, and the other coordinates, slow and fast, from the network's tempered
  distribution there: the chain of "What it does", with the outer parameters as its slow ones. Each cosmology then
  becomes a cluster of `k` as before. A batch holds `n_append * outer.k * k` points, the `outer.k * k` of a cluster of
  clusters consecutive and evaluated on one rank. With rho_o the cost of a cosmology at known outer coordinates it
  costs `n_append (1 + (outer.k - 1) rho_o + outer.k (k - 1) rho)` full evaluations (`dataset/fast_slow.py`, `cost`).
* **The convergence** reads the error at the first points of the clusters of clusters, the points the density filter
  chose. The log has two lines beside it: the error at the other cosmologies' first points, and at the remaining
  members; `RUN/fast_slow/batch_it_N.json` has all three, the outer chain's report under `outer`.
* **The boosts** (`outer.boost_k`): `acquisition.boost.n / (boost_k * outer.boost_k)` posterior points, each first
  `outer.boost_k` cosmologies from the network's posterior at its outer coordinates and then each cosmology a cluster
  of `boost_k`, by the same chains about the conditional Gaussian of their mode's samples.
* **The design** (`outer.design_k`): the design's cosmologies (`prior.n_samples / design_k`, a design of their own)
  take their outer coordinates in groups of `outer.design_k` from a third design of `n_samples / (design_k *
  outer.design_k)` points. A Latin hypercube then has one point in each of the `n_samples` strata of a fast
  coordinate, `design_k` in each stratum of a slow one and `design_k * outer.design_k` in each stratum of an outer
  one.

**Choosing `outer.k`.** The rule of "Choosing k" with rho_o in place of rho: for the low-reheating runs rho_o is about
10 / 190 on Planck and 20 / 200 on the H0 World Cup data, and the gain of 8 over independent cosmologies is about 5.5
and 4.4 (16 gives 7.9 and 5.6). The cosmologies of one value of T_RH differ in every other parameter, so a member is
worth more than a nuisance-only one; the batch has `n_append` distinct values of the outer parameters, which for one
parameter is plenty.

**Checked** by `tests/test_fast_slow.py` (the setting, the nested chains and designs, the boosts) and by
`tests/mpi_fast_slow_smoke.py`, part 4: a two-rank run of the loop on a toy theory code whose stage depends on one
slow parameter and keeps three results must solve that stage once per cluster of clusters in the design, the tempered
batches and a boost, and its theory code once per cosmology.

## Keep these

* A member's slow coordinates are copies of its cluster's first point. Anything between the draw and the
  likelihood that changes a coordinate must be a function of that coordinate alone (the launcher's rounding to
  single precision is), or the cache misses and every member is a full evaluation. `tests/mpi_fast_slow_smoke.py`
  counts the theory code's calculations in a two-rank run of the loop under both schedules.
* A cluster is evaluated on one rank, its members consecutively. Cobaya keeps three results per component.
  With `outer` the unit is the cluster of clusters (`FastSlowConfig.group`, `boost_group`, `design_group`): one
  rank, consecutive, so that the outer stage is solved once for all its cosmologies.
* The convergence reads the error at the first points only. The other members are drawn where the network puts the
  tempered distribution, not where the training set is thin, and their errors within a cluster are correlated.
* `n_append` counts clusters. The true calls of a batch are `n_append * k`, and the call journal counts them all.
* `cost_ratio` decides nothing. The loop does not know what a repeat costs.
