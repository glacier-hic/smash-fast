# SMASH as afterburner for GLACIER

Runs SMASH on the undecayed hadrons of GLACIER's hadron files, as a separate CPU step after the hydro
(GPU) job, and writes hadron files in the same layout. It does not need GLACIER itself, only its files.

## Set up

```bash
afterburner/setup_env.sh -j 16        # 1-2 minutes with 20 cores; run again to continue
conda activate smash-afterburner
python afterburner/test_afterburner.py
```

The script makes the conda environment `smash-afterburner` (`environment.yml`: compiler, GSL, Eigen,
Python, h5py), builds Pythia 8.316 in `pythia8316/` and SMASH in `build/`. It needs conda (miniforge).
SMASH 3.3 takes exactly Pythia 8.316, which conda-forge does not have; GLACIER has another version, so
the two keep separate environments. `PYTHIA8_PREFIX=DIR` uses a Pythia 8.316 that is there already.
Tested on Linux aarch64 (DGX Spark / GB10).

## Run

```bash
python afterburner/run_afterburner.py FILE|DIR ... [-j 20] [--samples 10] [--out DIR]
```

| | |
|---|---|
| input | `<stem>_hadrons_bulk_{bg,jet}_primary.h5`: `run_prod_jet.py` or `hadronize.py` with `--keep-primaries N` |
| output | `<stem>_smash_hadrons_bulk_{bg,jet}.h5`, read by `HadronFile`, `JetEvents.from_stem("<stem>_smash")` ... |
| `-j` | SMASH processes at the same time, one thread each (default: half the cores) |
| `--samples N` | the first N samples of every unit (default: all in the file) |
| `--chunk` | samples per process (default 5); small tasks fill fast and slow cores evenly |
| `--end-time`, `--delta-time`, `-c YAML` | settings other than `config.yaml`'s |

Finished files are skipped, so the same command continues an interrupted run; a file with the final
name is always complete. Temporary files go to `/dev/shm` (`--tmp`) and are deleted after each task.
The hadrons depend on `--seed` and `--chunk`, not on `-j`.

**What changes on the way in:** hadrons get SMASH's pole mass (single precision does not keep the mass
at large rapidity) and a shift of at most 1e-4 fm in x and y (SMASH refuses more than two hadrons at one
point, iSS puts all of a surface cell at its centre). Hadrons SMASH does not know go to the output
unchanged; their number is in the attribute `smash_unknown_hadrons`.

**In the output:** decay level `base` (pi0, eta, Sigma0, K0 stable), which the readers decay further as
usual; `x` is the point of the last interaction or of the production; `pstat` is 27. The settings as
used are in the attribute `smash_config`.

**Not covered:** jet fragments (`jet_frag`) from the colorless hadronization have no positions and do
not go through SMASH. At large rapidity, hadrons that are made after `--end-time` leave SMASH without
having interacted (lab time: with 200 fm/c from about |y| = 3).

## Settings and speed

Pb+Pb 0-10 % at 5.02 TeV, 19,400 primaries per sample, one fast core of a GB10, without the start:

| | step (fm/c) | end (fm/c) | s per sample |
|---|---|---|---|
| SMASH 3.3 | 0.5 | 1000 | 228 |
| SMASH 3.3 | 0.5 / 1 | 200 | 21 / 16 |
| `main-fast` with lazy propagation | 0.5 | 200 | 16-17 |
| **this branch, `config.yaml`** | 1 | 200 | **4.1** |

With all 20 cores busy (10 fast, 10 slow) a whole run of the driver (5 files, 20 different Pb+Pb 0-10 %
backgrounds, 20 samples each) made **7,900 samples per hour**.

SMASH starts in 0.1 s: its tables (cross sections, decay widths, normalizations of the spectral
functions; 3 MB) are made once per build, by the first run in about 30 s, and kept in
`build/afterburner_tables_*`. They hold the exact binary numbers, so the results are the same.

JETSCAPE's defaults (0.05 and 1000 fm/c) take more than 12 minutes per sample. About 70 % of SMASH
3.3's time is the search for pairs, less than 5 % cross sections and final states.

Two options make the search faster; both are on by default on this branch, for every run:

* `Collision_Term: {Max_Cells_Factor: 3.0}`: SMASH allows at most (number of particles)^(1/3) grid cells
  per axis. Once the event has expanded, these cells are several times larger than needed. The factor
  raises the limit, and empty cells are skipped. Not used in a box.
* `Collision_Term: {Lazy_Propagation: true}`: only the particles near a collision are moved to its time.

A third change has no option, because the results stay the same bit by bit: pairs that are too far apart
or do not meet within the step are sorted out before anything is copied, both in the grid and in the
search for new partners after each collision.

Neither option changes which collisions are possible, but both change the sequence of random numbers or the
rounding: results agree statistically, not event by event. `1.0` and `false` give `main-fast`'s results
bit by bit.

Physics check, 40 samples, |y| < 1, from the profiling version of these changes (+- statistical):

| | iSS decays only | SMASH 3.3 | with both options |
|---|---|---|---|
| pi+- | 2906.5 +- 7.6 | 3017.0 +- 7.7 | 3016.7 +- 8.2 |
| K+- | 535.5 +- 4.0 | 520.8 +- 3.2 | 523.3 +- 2.8 |
| p + pbar | 217.2 +- 2.4 | 173.6 +- 2.0 | 171.9 +- 1.8 |
| mean pT of p + pbar (GeV) | 1.211 +- 0.007 | 1.439 +- 0.008 | 1.439 +- 0.008 |

200 against 1000 fm/c: no significant difference for |y| < 1, so far with 3 events only.
