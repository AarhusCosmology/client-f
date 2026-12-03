# The far tail of the training targets

```yaml
training:
  target_tail: 1000          # the default since 3 December 2026; null: the targets as they are
  target_tail_boosts: true   # the default; false: the boosts train on the targets as they are
```

With D' = `target_tail` x `acquisition.target_temperature` x ndim / 2, a training target at depth d = best - y below the
best value of the training set becomes, when d > D',

    D' (1 + ln(d / D'))

(`training/target_tail.py`). The map is continuous with a continuous first derivative, monotonic, and the identity
within D' of the best, where every posterior, profile and evidence of the run lives. It acts on the arrays a training
sees: the network, its msre loss and ESS floor, its output scale, the members' selection set and the audit's
fine-tunes. The training set's files keep the true values, and the error printed at a tempered batch compares the
expanded predictions with true values. With `target_tail_boosts` it acts in the boost phase's trainings too.

For 44 parameters at T = 7, D' is 154 000 log-units, 22 000 posterior widths (T ndim / 2 is where the tempered chain
sits). A run whose training sets hold no point that deep trains on the same arrays as without the setting.

## Why

In a wide box a few design points lie thousands of times deeper than the posterior, and they set the network's output
scale: the targets are standardised by their spread, and the posterior's structure of a few log-units must then be
resolved at a small fraction of it. On the Euclid 44-parameter LambdaCDM likelihood (CLOE, real evaluations, seed 42):

| design | median depth | beyond D' | below -1e6 | target spread | capped |
|---|---|---|---|---|---|
| ±10 whitened sigma | 2370 | 0.9% | 0 | 3.7e4 | 2.8e4 |
| ±25 whitened sigma | 4462 | 6.6% | 107 (to -2.9e8) | 8.6e6 | 1.5e5 |
| ±10 Fisher sigma, not whitened | 77 870 | 35% | 324 (to -2.6e7) | 1.1e6 | 1.8e5 |

Without the cap the ±25 sigma box's spread is 230 times the ±10 sigma box's; with it, 5 times.

## Full loops (3 December 2026)

The real CLOE likelihood on Grendel, the hand-over by `tempered_batch_scatter` (1.2 T for two networks running), each
run against a control of the same design byte for byte:

| box | hand-over, control | with the cap |
|---|---|---|
| ±10 whitened sigma | 5 | 5 |
| ±15 whitened sigma | 10 | 5 |
| ±20 whitened sigma | 11 | 6 |
| ±25 whitened sigma | 25 | 8 |

At ±25 sigma the cap took the scatter at network 1's batch from 606 to 45.5, the control's late false maximum (+40 272
at network 11) did not appear, and the loop handed over after 28 333 true evaluations instead of 83 449. Its last
tempered chain agreed with the control's last (means within 0.24 sd, widths 0.80-1.03).

The boosts (5 of 3000 points; scatter of network minus truth at each boost's own points, which the network had not
seen):

| run | boost 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| ±10 sigma, control | 1.34 | 2.47 | 0.792 | 0.641 | 0.52 |
| ±10 sigma, the cap in both phases | 1.18 | 1.28 | 0.728 | 0.581 | 0.471 |
| ±25 sigma, the cap in the tempered loop only | 2.13 | 4.51 | | | |
| ±25 sigma, the cap in both phases | 2.13 | 4.04 | | | |

The first boost batch is the hand-over network's, trained in the tempered loop; the second network is the first
trained on boost points, from random weights with the quadratic background fitted. The corrected evidence of the ±10
sigma runs was the same with and without the cap (-42.98 in Nautilus's convention at network 8 of both), and that of
the ±25 sigma run's first boost agreed with the ±10 sigma one to 0.01 ± 0.13 once the boxes' volumes are accounted for.
The boosts did not need the cap at ±25 sigma (4.51 without it in the boosts); it was lower at every boost compared, so
it is on by default there too.

A 58-parameter Gaussian whose design is mostly far tail (2460 of 3100 points beyond D' = 203 000) gained less: network
0's scatter at its batch was halved (817 against 1610) and network 11's was 8.4 against 9.8, and the late false
maximum the audit met before its search was +12 592 at network 9 against +227 530. At networks 3 and 4 the audit met
higher maxima with the cap (+15 033 and +5753 against +86 and +45) and removed them.

## Where it acts

Points beyond D' in the training sets of earlier real runs: the 49-parameter Planck run 0, a DUNE neutrino run 0 (both
unchanged by the default), the axion runs 2 and 11-12, CLOE LambdaCDM 29 and LambdaCDM + m_nu 46 (the ±10 whitened
sigma boxes), SIDR + DRMD 1355 of 6100 design points. The far points are all in the design; later batches lie near the
posterior and never add to them.
