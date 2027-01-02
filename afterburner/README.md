# SMASH as afterburner for GLACIER

Runs SMASH on the undecayed hadrons of GLACIER's hadron files, as a separate CPU step after the hydro
(GPU) job, and writes hadron files in the same layout. It does not need GLACIER itself, only its files.

## Step by step

**1. Get and build it** (once per machine; needs conda, on macOS also Apple's command line
tools: `xcode-select --install`; takes 1-2 minutes):

```bash
git clone https://github.com/glacier-hic/smash-fast.git
cd smash-fast
afterburner/setup_env.sh -j 16
```

**2. Activate and test.** The first run makes SMASH's tables (~30 s), after that the test takes 1 s:

```bash
conda activate smash-afterburner
python afterburner/test_afterburner.py          # the last line must be: OK
```

**3. Have the undecayed hadrons.** The input is `*_primary.h5`, which GLACIER writes next to the normal
hadron files. In a folder `out/` of a production look for `ls out/*_primary.h5`. They are written by

* `run_prod_jet.py --hadrons-only`: always, unless `--keep-primaries 0` was given;
* `glacier-hadronize out --keep-primaries 20 ...` (from `*_particlize.h5` files): only with this option,
  here for the first 20 samples of every unit.

The normal hadron files cannot be used instead: their resonances have decayed already.

**4. Try one file** with one sample per unit (one unit = one hydro event):

```bash
python afterburner/run_afterburner.py out/NAME_hadrons_bulk_bg_primary.h5 --samples 1 --out try -j 8
```

It ends with a line such as `4 samples in 16 s (883 per hour)`.

**5. Run everything**, both legs (with jet: `bulk_jet`, without: `bulk_bg`) of all files in the folder:

```bash
python afterburner/run_afterburner.py out --out out_smash -j 20
```

The output is usable for |y| < 2: farther forward the hadrons are not finished after 200 fm/c, and beyond
|eta_s| = 3.3 they are left out. For an analysis at |y| < 1 add `--end-time 100`, 2.5 times as fast. More in
[Which rapidities are usable](#which-rapidities-are-usable-end-time-and-eta-cut).

`-j` is the number of cores to use. If it stops for any reason, give the same command again: finished
files are skipped. For a long run in the background: `nohup python ... > smash.log 2>&1 &`.

**6. Read the result** with GLACIER's Python package, in GLACIER's environment. Give the folder of the
original files, as always, and say that the bulk is to come from SMASH:

```python
import numpy as np
from pyglacier.hadrons_h5 import HadronFileReader

after = HadronFileReader("out", afterburner="smash", afterburner_dir="out_smash")
before = HadronFileReader("out")                # the same events without SMASH

ev = after.jet_event(0, 0)                      # event 0, sample 0: pid, p = (E, px, py, pz), x, ...
bins = np.linspace(-1, 1, 11)
dN, err = after.hist("bulk_bg", "eta", bins, mask="charged")
wake, err = after.jet_minus_background("eta", bins, mask="charged")
```

`bulk_jet` and `bulk_bg` are then SMASH's files. The jet's own hadrons (`jet_frag`) did not go through
SMASH and come from the original files. `ev["origin"]` tells them apart: 0 bulk, 1 jet. If a SMASH file is
missing, the reader stops with an error that names it. If the SMASH files are in `out` too (step 5
without `--out`), leave out `afterburner_dir`.

The same for the files of one job: `JetEvents.from_stem("out/NAME", afterburner="smash",
afterburner_dir="out_smash")`. One SMASH file alone opens with `HadronFile`, like any hadron file.

**This needs a GLACIER newer than 1.4.0:** the option `afterburner` is on `main` of glacier-hic/glacier since
2027-01-01 (#51). Older versions do not know it. There, keep the SMASH files in
a folder of their own, otherwise every event is read twice, and name the files of a job one by one:

```python
from pyglacier.hadrons_h5 import JetEvents

jets = JetEvents("out_smash/NAME_smash_hadrons_bulk_jet.h5", "out/NAME_hadrons_jet_frag.h5",
                 "out_smash/NAME_smash_hadrons_bulk_bg.h5")
```

**With the wake from a trained model** (`run_prod_jet.py --wake-model`) there is no `bulk_jet`: only the
background goes through SMASH. The wake's hadrons have no positions, and some are negative (to be
subtracted). The reader adds them as the model gives them, and warns about it. In single events
`ev["weight"]` is -1 for the hadrons to subtract and 1 for all others.

**If something goes wrong**

| | |
|---|---|
| `not named <stem>_hadrons_<tag>_primary.h5` | that is a normal hadron file: step 3 |
| `/dev/shm` is small (containers, some clusters) | `--tmp DIR` on a local disk |
| a file was made with other settings | `--force` makes it again, or use another `--out` |
| after `git pull` | run `afterburner/setup_env.sh` again; the tables are then made once more |

## About the set-up

The script makes the conda environment `smash-afterburner` (`environment.yml`: compiler, GSL, Eigen,
Python, h5py), builds Pythia 8.316 in `pythia8316/` and SMASH in `build/`. It needs conda (miniforge).
SMASH 3.3 takes exactly Pythia 8.316, which conda-forge does not have; GLACIER has another version, so
the two keep separate environments. `PYTHIA8_PREFIX=DIR` uses a Pythia 8.316 that is there already.
Tested on Linux aarch64 (DGX Spark / GB10) and macOS on Apple silicon (M3 Max).

On macOS the script compiles with Apple's compiler and the OpenMP of the conda environment. Linked with conda's
linker, SMASH does not accept its own input keys (`"Collision_Term: Strings" is not a valid SMASH input key`), and
Homebrew's OpenMP next to conda's stops it at the start. On an M3 Max (12 fast cores) `-j 12` is the best choice:
31,000 samples of Au+Au 0-10 % per hour, 51,000 with `--end-time 100`; `-j 16` is not faster.

## Options and files

```bash
python afterburner/run_afterburner.py FILE|DIR ... [-j 20] [--samples 10] [--out DIR]
```

| | |
|---|---|
| input | `<stem>_hadrons_bulk_{bg,jet}_primary.h5`: `run_prod_jet.py` or `hadronize.py` with `--keep-primaries N` |
| output | `<stem>_smash_hadrons_bulk_{bg,jet}.h5` in `--out` (default: next to the input), read with `HadronFileReader(..., afterburner="smash")`: step 6 |
| `-j` | SMASH processes at the same time, one thread each (default: half the cores) |
| `--samples N` | the first N samples of every unit (default: all in the file) |
| `--chunk` | samples per process (default 5); small tasks fill fast and slow cores evenly |
| `--end-time T` | lab time in fm/c (default 200); 100 is enough for \|y\| < 1 and 2.5 times as fast |
| `--eta-cut auto\|off\|X` | leave out hadrons beyond this \|eta_s\| (default: from the end time, 3.3 for 200 fm/c), [see below](#which-rapidities-are-usable-end-time-and-eta-cut) |
| `--delta-time`, `-c YAML` | settings other than `config.yaml`'s |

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

**Not covered:** jet fragments (`jet_frag`) from the colorless hadronization and the hadrons of a modelled
wake (`bulk_wake`) have no positions and do not go through SMASH.

## Which rapidities are usable: end time and eta cut

**Forward hadrons are not finished at the end time. Do not use them.** `--end-time` is a time in the lab, and
there a hadron at space-time rapidity eta_s lives slower: what happens at the proper time tau happens at
t = tau cosh(eta_s). In Pb+Pb 0-10 % at 5.02 TeV iSS makes the hadrons at tau of about 10 fm/c, and 95 % of
the collisions are over at tau = 40 fm/c. With 200 fm/c that means: up to |eta_s| = 2.3 the collisions are
over; at 3-3.5 half of them are missing; beyond 4 nearly all hadrons would only be made after the end.

So the driver **leaves hadrons out beyond |eta_s| = acosh(end time / 40) + 1**, before SMASH and in the output.
The 1 is a margin: hadrons near the edge lack collision partners and decay products from outside.

**Choose the end time by the rapidity you need** (`--end-time`; the cut follows from it). Measured with 80
samples of Pb+Pb 0-10 % on 20 cores (GB10), yields relative to 200 fm/c without a cut:

| `--end-time` | Hadrons kept | Usable for | Pion yield there | Time for 80 samples | Samples per hour |
|---|---|---|---|---|---|
| 200, with `--eta-cut off` | all | \|y\| < 2 | reference | 53 s | 5,500 |
| 200 (default) | \|eta_s\| < 3.3 | \|y\| < 2 | -0.7 +- 0.4 % at most (1.5-2) | 42 s | 6,900 |
| **100** | \|eta_s\| < 2.6 | **\|y\| < 1** | -0.3 +- 0.2 % | **21 s** | **13,900** |
| 62 | \|eta_s\| < 2.0 | \|y\| < 0.5 | -0.7 +- 0.3 % | 13 s | 22,300 |

In these ranges the yields of K, p and Lambda and the mean pT agree within about 2 standard deviations, one
or two values slightly above that. **For an analysis at |y| < 1 take `--end-time 100`.** Outside the range
the output is not complete: with the default, |y| 2-2.5 has 2.5 % fewer pions, 2.5-3 has 15 % fewer.

**RHIC: the same choice holds for Au+Au at 200 GeV.** The collisions are over earlier there (95 % at tau = 30
fm/c, against 43 in Pb+Pb measured the same way; 2 samples each, |eta_s| < 1), so the 40 fm/c are on the safe
side. 320 samples of Au+Au 0-10 % on 18 cores, pion yields relative to 200 fm/c without a cut:

| `--end-time` | Hadrons kept | Usable for | Pion yield there | Time for 320 samples | Samples per hour |
|---|---|---|---|---|---|
| 200, with `--eta-cut off` | all | \|y\| < 2 | reference | 30 s | 39,000 |
| 200 (default) | \|eta_s\| < 3.3 | \|y\| < 2 | -0.3 +- 0.3 % (1.5-2) | 26 s | 45,000 |
| **100** | \|eta_s\| < 2.6 | **\|y\| < 1** | -0.3 +- 0.2 % | **14 s** | **82,000** |
| 62 | \|eta_s\| < 2.0 | \|y\| < 0.5 | -0.3 +- 0.3 % | 9 s | 122,000 |

K, p and Lambda yields agree within about 2 standard deviations in these ranges, and so does the mean pT,
except that of the pions in two places (+0.3 % for 100 fm/c, +0.5 % for the default at |y| 1.5-2).

The output says it too: the attributes `smash_eta_complete` (2.3 for 200 fm/c), `smash_eta_cut` and
`smash_cut_hadrons` (number left out). `--eta-cut X` sets another cut, `--eta-cut off` none. For forward
rapidities take a longer end time: 1000 fm/c is complete up to |eta_s| = 3.9.

Not tested: peripheral collisions and smaller systems, which should be finished earlier, and the energies of
the beam energy scan, where the nuclei take longer to pass through each other and eta_s follows y less closely.

## How it uses the cores

Each event runs on one core, and many events run at the same time: the driver starts `-j` independent
SMASH processes with one thread each, and every process works through a small batch of samples
(`--chunk`). On a GB10, Pb+Pb 0-10 %:

| | |
|---|---|
| one event | 1 core, about 4 s |
| `-j 20`, all cores | 20 events at once, one finished every 0.45 s |

**Why not several threads per event?** SMASH can do that (OpenMP), but it does not help here. The
collisions of an event have to be carried out one after the other, because each one changes what can
happen next; only the search for pairs can be split, and that is no longer the large part. Measured for
one event, with the same hadrons each time:

| threads | 1 | 4 | 10 |
|---|---|---|---|
| s per event | 3.8 | 4.2 | 4.7 |

Separate processes share nothing but the memory of the machine, so every core adds events. 20 processes
are still not 20 times as fast as one: on a GB10 half of the cores are of the slow type, and all of them
share the memory bandwidth.

**On a cluster** the same holds across nodes: give every job its own input files and `-j` the number of
cores it has. Nothing has to be exchanged between jobs.

## Settings and speed

Pb+Pb 0-10 % at 5.02 TeV, 19,400 primaries per sample, one fast core of a GB10, without the start:

| | step (fm/c) | end (fm/c) | s per sample |
|---|---|---|---|
| SMASH 3.3 | 0.5 | 1000 | 228 |
| SMASH 3.3 | 0.5 / 1 | 200 | 21 / 16 |
| `main-fast` before #9, with lazy propagation | 0.5 | 200 | 16-17 |
| **now, `config.yaml`** | 1 | 200 | **4.1** |

With all 20 cores busy (10 fast, 10 slow) a whole run of the driver (5 files, 20 different Pb+Pb 0-10 %
backgrounds, 20 samples each) made **7,900 samples per hour**.

SMASH starts in 0.1 s: its tables (cross sections, decay widths, normalizations of the spectral
functions; 3 MB) are made once per build, by the first run in about 30 s, and kept in
`build/afterburner_tables_*`. They hold the exact binary numbers, so the results are the same.

JETSCAPE's defaults (0.05 and 1000 fm/c) take more than 12 minutes per sample. About 70 % of SMASH
3.3's time is the search for pairs, less than 5 % cross sections and final states.

Two options make the search faster; both are on by default in smash-fast, for every run, and
set in `afterburner/config.yaml`:

* `Collision_Term: {Max_Cells_Factor: 3.0}`: SMASH allows at most (number of particles)^(1/3) grid cells
  per axis. Once the event has expanded, these cells are several times larger than needed. The factor
  raises the limit, and empty cells are skipped. Not used in a box.
* `Collision_Term: {Lazy_Propagation: true}`: only the particles near a collision are moved to its time.

A third change has no option, because the results stay the same bit by bit: pairs that are too far apart
or do not meet within the step are sorted out before anything is copied, both in the grid and in the
search for new partners after each collision.

Neither option changes which collisions are possible, but both change the sequence of random numbers or the
rounding: results agree statistically, not event by event. To turn them back, set `1.0` and `false` in
`afterburner/config.yaml`; more in [README_FAST](../README_FAST.md#changed-defaults-and-how-to-turn-them-back).

Physics check, 40 samples, |y| < 1, from the profiling version of these changes (+- statistical):

| | iSS decays only | SMASH 3.3 | with both options |
|---|---|---|---|
| pi+- | 2906.5 +- 7.6 | 3017.0 +- 7.7 | 3016.7 +- 8.2 |
| K+- | 535.5 +- 4.0 | 520.8 +- 3.2 | 523.3 +- 2.8 |
| p + pbar | 217.2 +- 2.4 | 173.6 +- 2.0 | 171.9 +- 1.8 |
| mean pT of p + pbar (GeV) | 1.211 +- 0.007 | 1.439 +- 0.008 | 1.439 +- 0.008 |

200 against 1000 fm/c: no significant difference for |y| < 1, so far with 3 events only.
