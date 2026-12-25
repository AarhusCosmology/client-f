# Points for the idle ranks (`acquisition.idle_points`)

**Status, 19 December 2026.** Opt-in, in the boosts only, and for runs that train one network per iteration
(`training.members` 1). In the boosts what it saves is the evaluation of a boost, and with fast/slow clusters and
ranks bound to sockets that is a small part of a boost network's time: in the third test (below) about 6 of 41
minutes per Planck boost network, 6 to 7% of a whole run, and 2 to 3% in SINU, at the same accuracy at the first
boosts. It pays where a boost's true calls are slow beside the training, as in SIDR+DRMD (about 17% of a run
expected, not run in this design). With `acquisition.fast_slow.outer` the extras are clusters of clusters as the
batches are [C], not yet run on a real likelihood. Tags: [M] measured for this note, [P] measured earlier and not
repeated, [C] the code says so.

**In the boosts only (Steen, 19 December 2026).** No extras are drawn beside a tempered batch: in the tempered phase
the posterior still moves from network to network, and the hand-over to the boosts is decided on the error at the
network's own picks. The setting needs `acquisition.boost`, and refuses `training.members` above 1, whose members
train on the ranks that would evaluate the extras. The first boost draws all its points, and `after` keeps the extras
out of more of the first boosts. With `boost.density_filter` the extras come out of the boost's filter (below). The
first two tests (15 and 18 December) ran earlier designs, with extras in the tempered phase too and unfiltered boost
extras; the third (19 December) ran this one.

## What it is for

Between two batches rank 0 works alone: it trains the next network, builds the region, samples and draws the next
batch. In the calendar runs that took 25 to 37% of the wall time, with 47 of 48 ranks waiting [P]
(client_calendar_runs.md, item 3). Rank 0's training uses 8 threads: 8 train about twice as fast as 1 and 48 are
slower than 8 (hpc/submit_client.sh) [P], so the other cores of its node and every core of the other nodes are
free.

Replayed on the calendar runs, those cores could have evaluated, in the gaps, 63% of the core-time the batches
took [M]: per run the median gap holds 55 to 113% of a batch's evaluations, 50% in SIDR and 29% in door 18, whose
gaps are short beside its batches and filled by slow audit calls (free_points.py in the probe below).

## The first test (15 December 2026)

Three runs with the standard settings of 13 December (Planck 49 parameters, SINU, SIDR+DRMD), each twice at the same
time on q40 nodes from the same copy of the branch (0606065): without the setting, and with the first design, in
which the extras (up to 1.5 batches) joined the next batch, and in the boosts counted against the next boost down to
half of every mode's draws [M]:

| | hours to the tenth boost, without -> with | scatter at the tenth boost |
|---|---|---|
| SINU, 1 node | 9.25 -> 15.1 | 0.041 -> 0.036 |
| Planck 49, 1 node | 17.8 -> 30.0 | 0.22 -> 0.13 |
| SIDR+DRMD, 2 nodes | 28.4 -> 37.4 | 0.099 -> 0.050 |

* **The gap is not fixed.** Rank 0's time per network grows with the training set: the network trains 400 epochs on
  every point in the boosts, and the derived-parameter emulator is retrained on every point every iteration. The
  extras made the training set 1.7 to 2.1 times as large, and the gaps they fill grew with it.
* **A loaded socket slows rank 0.** Rank 0's training took 12 to 14 ms per step while 32 ranks of its node evaluated
  extras and 8 to 9 ms once they were done, in all three runs; its sampler, mostly serial, 1.3 to 1.4 times as long.
  A slower core, not too few cores: most likely the turbo clock of a fully loaded socket (a Xeon Gold 6230 turbos to
  3.9 GHz on one core and about 2.5 to 2.8 GHz on all twenty), or its cache and memory bandwidth.
* **The extras bought accuracy at the price of time.** At the same wall time the scatter at the boosts was the same
  in SINU and Planck and about 15% lower in SIDR after 25 hours. ln Z agreed in all three, and the boosts with half
  their draws from the network before showed nothing amiss.

So the test answered neither question it was for: what an older point is worth beside a fresh one, and what the gaps
give when they cost the training nothing. The design below asks both (Thomas, 17 December 2026).

## What it does

1. **Every batch and boost holds the points it would hold without the setting.** The extras evaluated in the gap
   before a batch take the place of as many of its own points: the batch draws only the rest. No share of a batch is
   kept for fresh points; with fast likelihoods the gap can evaluate all of it.
2. **The extras are collected first.** At the start of an acquisition every rank collects (`idle_points.collect`);
   rank 0 adds the extras it counts to the training set, and then draws the boost, so the boost's density filter
   (where `density_filter` is on) sees them and places the fresh points around them. Only whole clusters of
   `acquisition.fast_slow` count; a cluster cut off by the collection is dropped. Where a boost finds no mode and the
   iteration acquires a tempered batch instead, the extras of the boost before stay in the training set and take the
   place of none of the tempered batch's points, which draws all of them; nothing is drawn beside it.
3. **The extras are drawn beside the boost**, from the same network, at most `share` times the next boost; none
   beside a tempered batch, and none beside the first `after` boosts:
   * with `density_filter`: out of the boost's filter, after the boost's own points, as one weighted draw without
     replacement from the pool points it did not take, with the weights it would give the next point
     (`dataset/posterior_boost.py`, `select_posterior_boost(extra=)`, through `select_points(extra=)`); the pool is
     the one the whole boost would have, however many points the boost itself takes. The extras see the training set
     and the boost's own points, not each other;
   * without it: rows of the modes' chains, in the boost's shares of the modes (`dataset/boost.py`,
     `draw_boost(extra=)`);
   * with `acquisition.fast_slow` the extras are clusters as the boost is (`boost_k`), with generators of their own.
4. After the batch is evaluated rank 0 hands the extras out (`utils/idle_points.py`), shuffled in whole clusters so
   that a gap that does not reach all of them leaves out none of the modes more than the others, in contiguous slices
   cut between clusters, and only to ranks off its own socket (`keep_cores: socket`, below).
5. A rank evaluates its extras one by one whenever it waits for rank 0 (`utils/mpi_utils._idle_wait_for_master`: the
   wait of `bcast_idle`, at the start of every batch and audit and before every decision rank 0 broadcasts). It looks
   for rank 0's message between two points, so a broadcast waits at most for the point in hand.
6. **The reports.**
   * A tempered network's error, which decides the hand-over to the boosts, is taken at its own batch only: there
     are no extras in the tempered phase.
   * A boost's report (the network's error at its boost, the corrected weights of the modes, ln Z with the true
     values) stands on the network's own draws: the fresh points of its boost and its extras, which are posterior
     draws of the same network and are evaluated in the next gap. It is written at the boost with the fresh points
     and written again, complete, at the next batch (`boost_it_N.json` says how many of each it stands on). With
     `acquisition.fast_slow.boost_k` an extra keeps the cluster it was drawn in, whole or cut off by the gap, as
     the unit of the error of ln Z ([boost.md](boost.md), "The evidence"). Beside
     the last boost only as many extras are drawn as it lacked fresh points, for its report: they are collected after
     the loop and join no training set.
7. Their calls are journalled under the stage `idle/itN`, N the network that drew them;
   `RUN/idle_points/idle_it_N.json` records how many were handed out, evaluated, counted and added, per rank.

So in the boosts network N + 1 is trained on the points of boost N less as many as the gap gave, and those are
network N - 1's: a point is at most one network older than it would be without the setting. What the setting saves is the
evaluation of those points in the batch; what it costs is their age.

## Where the extras are evaluated

Rank 0 trains on the socket it runs on, and the extras must not load it: with `keep_cores: socket` (the default) the
ranks on rank 0's socket get none, and the other socket of its node and every other node do. That takes ranks bound
to sockets. `hpc/submit_client.sh` starts its ranks unbound unless `MPI_LAUNCHER` names another launch:

```sh
MPI_LAUNCHER="mpirun --map-by core --bind-to socket" sbatch submit_client.sh <RUN>
# ranks 0-19 on socket 0 and 20-39 on socket 1 of a q40 node
```

Each rank may run anywhere on its socket, so rank 0's TensorFlow threads have the 20 cores of its socket, 19 of them
held by waiting ranks that sleep, and a batch still runs one rank per core. Every rank reads its CPUs
(`os.sched_getaffinity`) and their sockets (`/sys/devices/system/cpu/cpuN/topology/physical_package_id`) once, and
`setup` stops the run if a rank of rank 0's node may run on more than one socket: it would move onto rank 0's socket
whenever a core there is free. On a q40 node 20 of 40 ranks get extras, on two q40 nodes 60 of 80.
A socket probe (`socket_probe.py`, Thomas's copy of the kit, not in ClientCluster) measured the training beside unbound evaluating
ranks and beside ranks bound to the other socket: 1.44 and 1.01 times as long as beside sleeping ones on a q40 node,
1.30 and 1.00 on a q48 node [P] (17 December).

## Settings

```yaml
acquisition:
  idle_points:
    share: 1.0          # at most this share of a boost comes from the network before (0 < share <= 1)
    after: 0            # no extras beside the first this many boosts (the first boost never takes any)
    keep_cores: socket  # socket: no extras on rank 0's socket (ranks bound to sockets); or an integer: the first
                        # this many ranks of rank 0's node, rank 0 included; auto: TF_NUM_INTRAOP_THREADS, else 8
```

It needs `acquisition.boost` (refused otherwise). Without the key nothing changes, under MPI too: no extras are drawn, the generators of the batch are not touched,
the batch is drawn and evaluated as before, and `_idle_wait_for_master` sleeps as before. Not with
`training.members` above 1 (refused): the members train on the ranks that would evaluate the extras. With
`acquisition.audit.search_ranks` the audit's searches go to ranks 1, 2, ... in order; ranks off rank 0's socket that
take part may be in the middle of an extra when a search comes, and the search waits for it (one true call). Keep
`search_ranks` within rank 0's socket. With `acquisition.fast_slow.outer` the extras are clusters of clusters as the
batch's are, and a collection counts them in whole ones. Extras of a
stop by the convergence are dropped when the loop ends; their calls stay in the journal. A run continued from where
it stopped has no extras out: its first batch draws all its points, and the report of the boost before it stays the
one on its fresh points. Where the extras had taken the place of all of them, that boost has no report
(`boost_it_N.json` and `.csv`), and the region and the evidence tables go on without it.

* **Not reproducible with a fixed `seed`.** How many extras a gap evaluates depends on its timing, so the fresh
  points of a boost, and everything after them, differ between two runs with the same seed.
* **The region one network later.** With `boost.region` the region of network N + 1 is built from the boosts' points
  in the training set; where the gap covered boost N, those are the extras of network N - 1, and boost N's own draws
  join at the next batch.
* **The record.** `metrics.json` counts the extras of an acquisition apart from the batch's own points: `idle_evaluated`
  (evaluated in the gap before it) and `idle_added` (taking the place of points of the batch), while `n_evaluated` and
  `n_added` are the batch's own and `dataset_size` holds both; `metrics.md` adds a column. The fast/slow record of a
  boost (`fast_slow/boost_it_N.json`) counts its fresh points only. `idle_it_N.json` has the extras per rank and how
  long rank 0 waited for the ranks' points in hand (`waited`: the sum, over the calls to the ranks that found one in
  the middle of a point, of the longest such point; `longest_wait` the longest). In SIDR one call can take 91 s.

## Alternatives considered

* **The extras on top of the batch** (the first design, 15 December): no network has fewer fresh points, but every
  network has more points, and rank 0's work grows with them (above). The design above keeps the training set as it
  would be.
* **At least half of every mode's draws fresh** (the first design's limit in the boosts), so that a boost's report
  stood on fresh points. A boost's report now stands on its own draws, half of them evaluated a gap later, and the
  limit would halve what the gaps can give where they can give a whole batch.
* **Replacing a random share of a drawn batch** (collecting after the batch is drawn): the batch's density filter
  would not see the extras, and the fresh points would crowd where the extras already are.
* **Training before the batch is complete** (start network N + 1 at 80% of batch N and give it the rest later).
  Replayed with a dispatcher that withdraws ranks 0 to 7 at the threshold, it saved 12.0% of the wall time at 80%
  and 7.6% at 90% over the calendar runs [M]. With the chunked schedule the late points are not a random share:
  SINU's batches list the modes one after the other, and 36% of the dominant mode's points came back in the last 20%
  against 7% of the other mode's [M].
* **One queue for every true evaluation**, fresh work first, with extras filling the rest. It would also remove the
  idle tail of every batch (3.6% of the wall time over the calendar runs, 8.9% in SINU and 9.5% in door 18 [M]), but
  it changes the dispatch of every batch, and rank 0 would have to dispatch while it trains.

## The second test (18 December 2026)

The same three runs, each twice at the same time on q48 nodes from the same copy of the branch (d877662), both
launched with `mpirun --map-by core --bind-to socket`, with `idle_points: {}` (share 1, keep_cores socket) and without
[M]:

| | hand-over, h | tenth boost, h | scatter at the tenth boost | ln Z |
|---|---|---|---|---|
| SINU, 1 node, without | 2.54 (8 networks) | 6.35 | 0.041 | -5341.526 +- 0.004 |
| SINU, with | 2.57 (10 networks) | 6.79 | 0.044 | -5341.533 +- 0.003 |
| Planck 49, 1 node, without | 4.47 (8) | 10.2 | 0.142 | -15656.260 +- 0.011 |
| Planck 49, with | 3.40 (8) | 8.52 | 0.145 | -15656.256 +- 0.011 |
| SIDR+DRMD, 2 nodes, without | 6.42 (4) | 19.0 | 0.099 | -2932.409 +- 0.021 |
| SIDR+DRMD, with | 5.74 (4) | 15.0 | 0.106 | -2932.445 +- 0.022 |

* **No contention.** Rank 0's training took 6 ms per step in both arms, in the tempered networks and in the boosts, in
  all three runs; in the first test 12 to 14 beside the extras. A network had as many points in both arms, within 0.2%
  (Planck, SIDR).
* **The time saved is the batches' evaluation.** Per boost network, Planck's acquisition took 1.4 minutes in place of 6
  and SIDR's 15 in place of 41 (medians); per tempered network 6 to 11 in place of 16 (Planck) and 46 to 55 in place of
  67 to 72 (SIDR). The gaps gave whole boosts in SINU and Planck and 59 to 87% of one in SIDR; of the tempered batches
  every point in SINU, 36 to 74% in Planck, 21 to 36% in SIDR.
* **SINU's loss is the hand-over.** Its run with the setting handed over after 10 tempered networks, without it after 8,
  so every boost network trained on 16 000 points more. The five SINU runs of 13 to 18 December, with and without either
  design, handed over after 7, 8, 8, 10 and 11 networks: the spread of the criterion, not the setting. Its true calls
  are cheap: a boost's took 3 of about 22 minutes of a network, so the setting can save SINU at most about 5%.
* **Accuracy.** The boosts' scatter, network by network, agreed within the spread between runs: two SIDR runs without
  the setting (13 and 18 December) reached 0.074 and 0.099 at the tenth boost. Planck's networks with the setting were 1
  to 12% less accurate at all eight boosts from the third on, about 6% on average, close to the 4 to 5% a calendar
  network lost when retrained without a fifth of its last batch (`retrain.py`); less than half a boost. At the same wall
  time the runs with the setting were ahead: SIDR 0.106 against 0.138 after 15 hours. ln Z agreed within 1.4 sigma.
* **What the age costs.** In SINU a network (the second boost's) found a mode the truth does not have, 84 higher in ln L
  than the truth there and holding all of the network's weight. Its own points correct such a mode one network later;
  with the setting the next network trains on the extras of the network before, and the mode lived for two networks
  (scatter 40 at the second and third boosts) before it was gone at the fourth. The reports' corrected ln Z was right.
* **Left over.** In SIDR rank 0 waited up to 91 s per gap for a call in hand, one true call. The extras drawn beside the
  last tempered batch are evaluated and count for nothing at the first boost (8 000 to 10 000 calls, core-time, not wall
  time).

The runs without the setting were faster than the standard runs of 13 December on the same partition, which ran unbound
from an older CLiENT: Planck 11.2 -> 10.2 hours to the tenth boost, SIDR+DRMD 20.7 -> 19.0. The socket probe measured
the quiet training 26% faster bound on a q48 node [P], so the bound launch is most of it.

## The third test (19 December 2026): the boosts only

The design above, branched at the hand-over of the standard runs of 13 and 15 December (`branch_run.py --at H`), so
that both arms start from the same network and training set; each pair at the same time on q40 nodes from the same
copy of the branch (5afdd41), ranks bound to sockets in both arms, 20 of 40 ranks with extras [M]. Measured at the
first two or three boosts of each pair:

| | acquisition per boost network, min | time over the boosts both arms finished |
|---|---|---|
| Planck 49, without -> `{}` | 7.4 -> 1.7 | -10% (2 boosts) |
| Planck 49, `share: 0.5` | 7.4 -> 4.8 | -4% (2) |
| Planck 49, second run, without -> `{}` | 7.3 -> 1.7 | -11% (3) |
| SINU, without -> `{}` | 3.5 -> 2.2 | -2% (3) |
| SINU, second run, without -> `{}` | 3.5 -> 2.1 | -3% (3) |

* **The extras gave whole boosts** in both runs. The acquisition left is the boost's cooling and draw, which also
  draws the next extras. The first boost, which takes none, gains nothing: a Planck boost network took about 41
  minutes without the setting and 35 with it, so a run with ten boosts after a tempered phase about as long gains 6
  to 7%.
* **Training beside the extras** was at most half a minute (3%) slower per network.
* **`after: 2`** gave the networks of the run without the setting at its first two boosts, error and ln Z to the last
  digit.
* **Accuracy.** The error at the boosts and the corrected ln Z agreed at matched boosts within the scatter from boost
  to boost (Planck, third boost of the second run: 0.303 and 0.298; ln Z within 0.01 to 0.05).
* **Not tested here.** SIDR+DRMD, where the gap rather than the boost sets the limit; and the axion run, which trains
  12 members per network and so cannot take the setting.

## How it is checked

* `tests/test_idle_points.py`: the setting and its refusals (without `acquisition.boost`, with `training.members` above
  1); which ranks get extras, by count and by socket, and the refusal of unbound ranks; the batch with extras beside
  it is the one it was, point for point, and a batch that takes fewer points draws from the same pool; the boost's
  extras out of its density filter, from the pool of the whole boost; whole clusters of a collection; the wait
  evaluates extras in place of sleeping, under their stage, and is the wait it was without them; rank 0's wait per
  gap; the counts in `metrics.json`, and a file without them.
* `tests/mpi_idle_points_smoke.py` (in `tests/run_mpi_smokes.py`), on three and four ranks: the exchange; the boosts
  with filtered extras and the tempered batches untouched; `share: 0.5` with `after: 1`; the loop without the
  setting; a boost that finds no mode, whose tempered batch draws all its points; a run stopped and continued;
  clustered boosts, where the theory code runs once per extra cluster as per batch cluster; and clusters of clusters
  of 12, where the toy's stage of one parameter runs once per extra cluster of clusters.

## The probe

The replays and the retrainings behind the numbers of the calendar runs are in
`class_claude/benchmarks/client_partial_batch/` (not in this repository): `timeline.py`, `early_sim.py`,
`free_points.py`, `shuffle_sim.py`, `dispatch_sim.py`, `retrain.py`; the analysis of the tests is `idle_ab.py`
(`--test 2` for the second) and `idle_steps.py` there, and `compare_idle.py` of Thomas's copy of the kit. The
third test's pairs are queued and compared by `grendel/analysis/idle_points/` of the ClientCluster kit
(`queue_idle_points.sh`, `compare.py`).
