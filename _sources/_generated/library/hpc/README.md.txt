```{note}
Maintained source: [hpc/README.md](https://github.com/AarhusCosmology/client-f/blob/6daeb3606dff56eaba6c7605fc4b3a8b4cf4d17c/hpc/README.md). Measurements keep their original settings; consult the [current defaults](../../../configuration.md) before starting a new run.
```

# Real likelihoods on a cluster

`client.py` runs on its own under `mpirun`. This folder adds what the real runs of the method needed,
without changing a file of CLiENT. It is written for Cobaya, and the job scripts for Slurm with Open MPI;
adapt them to your machine.

| what | file |
|---|---|
| A run with an explicit training box, refused points and a call journal | `launch.py`, `domain.py`, `refused.py`, `mappings.py`, `loading.py`, `boltzmann_build.py` |
| An example job | `submit_client.sh` |
| The training box of a likelihood with many nuisance parameters | `analysis/find_centre.py`, `analysis/make_box.py` |
| A network against the true likelihood at its own posterior samples | `analysis/true_check.py`, `analysis/report.py`, `analysis/corner.py`, `analysis/chain_sampling.py` |
| Evidences corrected by those true values | `analysis/evidence_summary.py` |
| A branch of a run at an earlier network, with other settings | `analysis/branch_run.py` |
| A run's members' pilots scored again from its files, with and without each member's offset | `analysis/member_pilot_scores.py` |
| True profiles with managed backend processes | `true_profiles/` |
| A worked real-data example, LCDM on Planck + DESI | `runs/lcdm_planck_desi/` |

Each program describes its use and its arguments at its head.

## A run

A run is a folder `runs/<RUN>/` holding `client.yaml`, `cobaya.yaml` and `domain_bounds.json`, the training box as
`{name: [low, high]}`, with paths relative to this folder. `prior.n_sigma` must be null: the box is the file's.
A site that keeps its runs and job logs in a folder of its own beside CLiENT sets `CLIENT_HPC_DIR` to that folder:
the launcher then writes `logs/` there, and `report.py`, `corner.py` and `make_box.py` read `runs/` there.

```bash
mpirun -n N python launch.py runs/RUN/domain_bounds.json runs/RUN/client.yaml -n RUN -o results   # a new run
mpirun -n N python launch.py runs/RUN/domain_bounds.json results/<timestamp>_RUN -i 2             # continue
```

Compared with `client.py` itself, the launcher

- applies the training box of the file on all ranks, leaving Cobaya's prior densities as they are, and stops when
  a continued run is given another box;
- rounds batch points to single precision before they are evaluated, so that the coordinates in the training
  files are exactly those the likelihood saw;
- turns a logged error of Cobaya at a point, and a log-posterior of NaN, into a refused point, in place of
  stopping the run or withholding corrected weights;
- ends a job, after an acquisition CLiENT has committed, when rank 0's memory mappings are near the kernel's limit
  (`mappings.py`): the job fails with the command that continues the run, and nothing is done again;
- writes `logs/backend_<tag>.json` (the Boltzmann code, the commits of CLiENT and CLASS++, the box, the likelihoods)
  and one line per batch of true evaluations to `logs/evaluations_<tag>.jsonl`. CLiENT's commit is read from its
  checkout; CLASS++'s is recorded only when the job names it, as `CLASSPP_COMMIT` or `CLASSPP_BUILD_COMMIT`.

A run's `runs/<RUN>/job.env` is sourced by the job script and can set these:

| variable | unset | meaning |
|---|---|---|
| `CLIENT_REFUSED_VALUE` | `auto:0.05` | `auto[:T]`: refused points are -inf and are dropped until a batch of the network's own points (an acquisition's or a boost's) has more than the share T of them refused; from then on they get the median of the design's finite values and are trained on (`auto:1`: never). `design[:Q]`: the quantile Q (0.5 unless given) of the design's finite values, from the start. A number: that value, from the start. The value belongs to the run (`refused_value.json`; with `auto`, `refused_value_pending.json` until a batch switches it on), and a continued run must be given the same setting. It is never a finite true value: the true check and the evidence correction count refused points by it |
| `CLIENT_REFUSED_AUDIT` | `0` | `1`, with `auto`: the audit decides as well. The calls of one network's audit are counted together, and when more than the share T of them were refused (maxima of the network where the likelihood refuses) the first batch after that audit switches the value on. Opt-in: whether runs that went well would switch under it has not been measured (`refused.py`) |
| `CLIENT_MAPPINGS_STOP` | `0.9` | the job ends after a committed acquisition once rank 0 holds more than this share of the memory mappings the kernel allows (`vm.max_map_count`), to be continued in a new job; `0`: never. Compilations leave 1400 to 2300 mappings per iteration and a job that reaches the limit dies inside a training (`mappings.py`) |
| `CLIENT_LOAD_GROUP` | all at once | ranks build their likelihood this many at a time, for likelihoods that need far more memory while reading their data (HiLLiPoP) |
| `CLIENT_ENV` | not checked | the conda environment whose Boltzmann code the job must evaluate with |
| `CLASSPP_GUARD_DIR` | not used | classy must come from this folder's `lib/`: the patched build (see below) |
| `CLASSPP_BUILD_DIR`, `CLASSPP_BUILD_COMMIT` | not used | classy must come from this folder's `lib/`: an unpatched build of another CLASS++ commit, the one `CLASSPP_BUILD_COMMIT` names. Not with `CLASSPP_GUARD_DIR` |
| `CLASSPP_COMMIT` | not recorded | the commit of the environment's own CLASS++ build, for `logs/backend_<tag>.json` |

The settings for a real likelihood are `input/recommended_near_gaussian.yaml` and `input/recommended_non_gaussian.yaml`;
`docs/boost.md` says which to take.

## Checking a network

```bash
python analysis/report.py results/<timestamp>_RUN                                      # T = 1 chains and a summary
mpirun -n N python analysis/true_check.py results/<timestamp>_RUN --cobaya runs/RUN/cobaya.yaml \
    --domain runs/RUN/domain_bounds.json --networks 10 15 --points 500
python ../client.py evidence results/<timestamp>_RUN -i 15
python analysis/evidence_summary.py results/<timestamp>_RUN
```

The true check evaluates the true likelihood at posterior samples of a network: the direct measure of the network's
error where its posterior is. The summary corrects each evidence by those true values. It withholds the correction
when more than 5% of the evidence's own posterior lies where the true check has no sample, when the two do not
record the same target, and when a chain's weights are marked as not reliable.

A parameter sampled as the logarithm of a quantity (`log10Gamma`, any `log10...` input of CLASS++) has a prior flat
in the logarithm. For the posterior with a prior flat in the quantity itself, name such parameters to both programs:

```bash
python analysis/report.py results/<timestamp>_RUN --networks 15 --linear-prior log10Gamma
mpirun -n N python analysis/true_check.py results/<timestamp>_RUN --cobaya runs/RUN/cobaya.yaml \
    --domain runs/RUN/domain_bounds.json --networks 15 --points 500 --linear-prior log10Gamma
```

A network learned the log posterior with the run's prior, so a prior flat in 10^p adds ln(10) p to it: nothing is
trained again. The term is the same in the truth and the network, and the true check measures the network's error at
the new posterior's samples as before. That posterior may lie where the run put few points (a prior flat in 10^p
weighs the upper end of p's box most), so check it. Both write to `analysis/linear_prior_<p>[+<q>...]/`, and their
chains record the prior in their target: the run's own chains, `true_check.json` and the evidence summary are left
as they are.

## Branching a run

```bash
python analysis/branch_run.py results/<timestamp>_RUN --at 10 --set acquisition.boost.region=1.5
```

makes a new run directory that holds the run up to network 10 and starts its boosts there; the network must lie at or
before the source's own boost start. The source run stays as it is, and the branch keeps the source's call journals
apart from its own. Continue the branch as any run.

```bash
python analysis/branch_run.py results/<timestamp>_RUN --train-from 8 --set training.warm_start=false
```

branches inside the boosts instead: the branch holds networks 0 to 7 and the training set of network 8, keeps the
source's boost start, and trains network 8 and the later ones itself with the settings given.

## True profiles

```bash
python true_profiles/make_config.py results/<timestamp>_RUN --iteration 25 --out runs/RUN/profiles.yaml
sbatch true_profiles/submit_profiles.sh results/<timestamp>_RUN runs/RUN/profiles.yaml results_profiles/NAME
python true_profiles/status.py results_profiles/NAME
```

`make_config.py` takes `--hybrid-hops` and `--gtol` for the network scan, which a rugged network may need above
CLiENT's defaults (12 and 1e-4), `--training-starts` for a profile with a branch far from the network's best point
(`hybrid_training_starts`, docs/hybrid_optimisers.md), and sets the study's call budget to what its plan can use unless `--budget` is given.
The profile code starts its own backend processes: do not use `mpirun`. A refused point is -inf in a profile, never
the run's refused value. `CLIENT_CAMB_ACCURACY_TARGET` and `CLIENT_PROFILE_NEWTON` (overrides of `NewtonConfig`,
outside what that stage was validated with) are written beside the study, and a resumed study must be given the same.

## CLASS++ for spectra with dark acoustic oscillations

`patches/classpp_extrap_guard.patch` changes one case of `NonlinearModule::nonlinear_get_source`, the extrapolation of
the sources beyond the computed k that halofit and HMcode integrate over. Where the linear spectrum has dark acoustic
oscillations the last two table values can be nearly equal, and the default two-point fit then over- or underflows, which
gives a NaN P(k). Where the fit is well posed the expression is the original, and the spectra were bit for bit those of the
unpatched build at 40 random points and the best fit. It is a regularisation of uncalibrated halofit and HMcode output, not a model.

Apply it at the CLASS++ commit the run names and build into a folder of its own, source under `src/` and the Python extension
under `lib/` (CLASS++ compiles the path of its source tree into the library). Then set `CLASSPP_GUARD_DIR` to that
folder in the run's `job.env` and put its `lib/` first on `PYTHONPATH`. Leave the environment's own classy untouched.
An unpatched build of another commit is made and named the same way, with `CLASSPP_BUILD_DIR` and `CLASSPP_BUILD_COMMIT`.
On several nodes the job must pass these variables and `PYTHONPATH` to every rank (`mpirun -x`, as `submit_client.sh` does).
