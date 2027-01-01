#!/usr/bin/env python3
"""
run_afterburner.py -- SMASH on the undecayed hadrons of GLACIER's hadron files.

    python run_afterburner.py FILE|DIR ... [-j J] [--samples N] [--out DIR]

Every ``<stem>_hadrons_bulk_{bg,jet}_primary.h5`` (``run_prod_jet.py`` / ``hadronize.py`` with
``--keep-primaries``; DIR: all of them in it) gives ``<stem>_smash_hadrons_bulk_{bg,jet}.h5``, a
hadron file like GLACIER's own.  Files that are done are skipped, so the same command continues an
interrupted run.

The samples are split into tasks of ``--chunk`` samples; ``-j`` SMASH processes with one thread
each work on them (a process starts in about 0.1 s; only the first run of a build needs ~30 s more,
to make SMASH's tables).
Their input and output go through ``--tmp`` (default /dev/shm, a RAM disk) and are deleted at once.

The seed of a task follows from --seed, the file (its source_uuid and tag) and its first sample: a
rerun gives the same hadrons for the same --chunk, whatever -j, on the same machine and build.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smash_h5 as sh  # noqa: E402

REPO = HERE.parent
RUNNING: set = set()        # the SMASH processes of this run


def cut(s):
    """--eta-cut: auto, off or a positive number."""
    if s in ("auto", "off"):
        return s
    if not float(s) > 0:
        raise ValueError
    return float(s)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", nargs="+", help="*_primary.h5 files, or folders with them")
    p.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="SMASH processes at the same time")
    p.add_argument("--samples", type=int, default=0, help="first N samples of every unit (0: all)")
    p.add_argument("--tags", default="bulk_bg,bulk_jet", help="legs to run")
    p.add_argument("--out", type=Path, help="output folder (default: next to the input)")
    p.add_argument("--end-time", type=float, help="fm/c (default: config.yaml's)")
    p.add_argument("--delta-time", type=float, help="fm/c (default: config.yaml's)")
    p.add_argument("--eta-cut", type=cut, default="auto", metavar="auto|off|X",
                   help="leave out hadrons with |eta_s| > X; auto: acosh(End_Time / 40) + 1, 3.3 "
                        "for 200 fm/c (beyond it most collisions come after End_Time)")
    p.add_argument("--config", type=Path, default=HERE / "config.yaml")
    p.add_argument("-c", "--set", action="append", default=[], metavar="YAML",
                   help="more SMASH settings, e.g. 'Collision_Term: {Strings: false}'")
    p.add_argument("--chunk", type=int, default=5, help="samples per SMASH process")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--smash", type=Path, default=REPO / "build" / "smash")
    p.add_argument("--tmp", type=Path,
                   default=Path("/dev/shm" if os.access("/dev/shm", os.W_OK)
                                else tempfile.gettempdir()))
    p.add_argument("--force", action="store_true", help="run again even if the output exists")
    a = p.parse_args(argv)
    if a.jobs < 1 or a.chunk < 1 or a.samples < 0:
        p.error("--jobs and --chunk must be >= 1, --samples >= 0")
    if not os.access(a.smash, os.X_OK):
        p.error(f"no SMASH at {a.smash}: run {HERE / 'setup_env.sh'} or give --smash")
    a.smash = a.smash.resolve()
    return a


def inputs(a):
    tags, res = a.tags.split(","), []
    for i in map(Path, a.input):
        if i.is_dir():
            res += sorted(f for t in tags for f in i.glob(f"*_hadrons_{t}{sh.PRIMARY_SUFFIX}"))
        elif i.is_file():
            res.append(i)
        else:
            sys.exit(f"run_afterburner.py: {i} does not exist")
    return res


def environment(smash):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "SMASH_GPU": "off"}
    env.setdefault("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1")  # large pages: 4 % faster, same output
    data = smash.parent / "pythia8data.txt"                 # written by setup_env.sh
    if data.exists():
        env["PYTHIA8DATA"] = data.read_text().strip()
    return env


def end_time(a):
    """End_Time as SMASH will use it: of the config file, --end-time, -c (the last one counts)."""
    given = [] if a.end_time is None else [f"End_Time: {a.end_time}"]
    found = [t for s in (a.config.read_text(), *given, *a.set)
             for t in re.findall(r"^[^#\n]*\bEnd_Time:\s*([\d.eE+-]+)", s, re.M)]
    if not found:
        sys.exit(f"run_afterburner.py: no End_Time in {a.config}")
    return float(found[-1])


def smash(a, folder, n_events, seed, extra=()):
    """One SMASH process on folder/list -> its events (structured arrays)."""
    settings = ["General: {Randomseed: %d, Nevents: %d}" % (seed, n_events),
                'Modi: {List: {Filename: "list", File_Directory: "%s"}}' % folder,
                'Output: {Output_Interval: 1000000, Particles: {Format: ["Binary"], '
                'Only_Final: Yes, Quantities: [%s]}}' % ", ".join(f'"{q}"' for q in sh.QUANTITIES)]
    if a.end_time is not None:
        settings.append(f"General: {{End_Time: {a.end_time}}}")
    if a.delta_time is not None:
        settings.append(f"General: {{Delta_Time: {a.delta_time}}}")
    cmd = [str(a.smash), "-i", str(a.config), "-o", str(folder / "out")]
    for s in (*settings, *a.set, *extra):
        cmd += ["-c", s]
    log = folder / "log"
    with open(log, "w") as f:
        q = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=a.env, cwd=folder)
        RUNNING.add(q)
        try:
            code = q.wait()
        finally:
            RUNNING.discard(q)
    if code:
        raise RuntimeError(f"SMASH ended with code {code}:\n{log.read_text()[-1500:]}")
    a.used = (folder / "out" / "config.yaml").read_text()       # with all settings as used
    events = sh.read_binary(folder / "out" / "particles_custom.bin")
    if len(events) != n_events:
        raise RuntimeError(f"SMASH wrote {len(events)} of {n_events} events")
    return events


def task(a, prim, first):
    """Samples first ... first + chunk - 1 of a file -> ([dict pid, p, x], hadrons
    unknown to SMASH, hadrons beyond the cut, s)."""
    t0, rows = time.time(), prim.samples[first:first + a.chunk]
    seed = sh.seed_of(a.seed, prim.attrs.get("source_uuid", prim.path.name), prim.tag, first)
    folder = Path(tempfile.mkdtemp(prefix="task_", dir=a.work))
    try:
        # SMASH takes its tables from the folder that holds the output folder
        (folder / "tabulations").symlink_to(a.work / "tabulations")
        samples, n_cut = prim.read(rows), 0
        if a.eta_cut is not None:
            keep = [np.abs(sh.eta_s(x)) < a.eta_cut for _, _, x in samples]
            n_cut = int(sum((~k).sum() for k in keep))
            samples = [(pid[k], p[k], x[k]) for (pid, p, x), k in zip(samples, keep)]
        unknown = sh.write_list(folder / "list", samples, a.masses, seed)
        events = smash(a, folder, len(rows), seed)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    res = []
    for (pid, p, x), skip, h in zip(samples, unknown, events):
        res.append({
            "pid": np.concatenate([h["pdg"], pid[skip]]).astype(np.int32),
            "p": np.concatenate([np.column_stack([h[q] for q in ("p0", "px", "py", "pz")]),
                                 p[skip]]).astype(np.float32),
            "x": np.concatenate([sh.last_positions(h), x[skip]]).astype(np.float32)})
    return res, int(sum(s.sum() for s in unknown)), n_cut, time.time() - t0


def warm_up(a):
    """One pion: SMASH writes its tables (cross sections, decay widths), which every task then reads
    (0.1 s instead of 30 s).  They are kept next to the binary for the next run."""
    st = a.smash.stat()
    key = hashlib.sha1(f"{a.smash} {st.st_size} {st.st_mtime_ns}".encode()).hexdigest()[:12]
    cache, local = a.smash.parent / f"afterburner_tables_{key}", a.work / "tabulations"
    if cache.is_dir():
        shutil.copytree(cache, local)
        return
    print("first run with this binary: SMASH makes its tables (~30 s)", flush=True)
    folder = a.work / "warm_up"
    folder.mkdir()
    sh.write_list(folder / "list", [(np.array([211]), np.array([[.2, .1, .1, 0.]]),
                                     np.array([[1., 0., 0., 0.]]))], a.masses, 1)
    smash(a, folder, 1, 1, ["General: {End_Time: 2.0, Delta_Time: 1.0}"])
    shutil.move(str(folder / "tabulations"), local)
    shutil.rmtree(folder)
    try:
        part = Path(tempfile.mkdtemp(prefix=cache.name, dir=cache.parent))
        shutil.copytree(local, part, dirs_exist_ok=True)
        os.replace(part, cache)
    except OSError as e:                # read-only installation: made again next time
        print(f"(tables not kept: {e})")


def version(a):
    out = subprocess.run([str(a.smash), "--version"], capture_output=True, text=True, env=a.env)
    return out.stdout.strip().split("\n")[0]


def main(argv=None):
    a = options(argv)
    todo, skipped = [], 0
    for f in inputs(a):
        try:
            o = sh.output_path(f, a.out)
        except ValueError as e:
            sys.exit(f"run_afterburner.py: {e}")
        if o.exists() and not a.force:
            skipped += 1
        else:
            todo.append((f, o))
    print(f"{len(todo)} file(s) to do, {skipped} done before", flush=True)
    if not todo:
        return 0
    t_end, a.eta_cut = end_time(a), None if a.eta_cut == "off" else a.eta_cut
    if a.eta_cut == "auto":
        a.eta_cut = sh.eta_cut(t_end)
    complete = min(sh.eta_complete(t_end), np.inf if a.eta_cut is None else a.eta_cut)
    print(f"End_Time {t_end:g} fm/c: collisions complete up to about |eta_s| = {complete:.1f}; "
          + ("no cut" if a.eta_cut is None else f"hadrons beyond {a.eta_cut:.1f} are left out"),
          flush=True)
    a.env, a.masses = environment(a.smash), sh.pole_masses(REPO / "input" / "particles.txt")
    a.work = Path(tempfile.mkdtemp(prefix="smash_afterburner_", dir=a.tmp))
    stop = lambda *_: sys.exit(130)                     # noqa: E731  -> the finally below
    signal.signal(signal.SIGTERM, stop)
    t0, failed, total = time.time(), [], 0
    pool = ThreadPoolExecutor(a.jobs)
    try:
        warm_up(a)
        attrs = {"smash_version": version(a), "smash_seed": a.seed, "smash_chunk": a.chunk,
                 "smash_eta_cut": np.inf if a.eta_cut is None else a.eta_cut,
                 "smash_eta_complete": complete}
        files, running = iter(todo), {}                 # running: future -> (job, first)
        jobs = []                                       # files with tasks left, in order

        def next_task():
            """The next task of the files begun, else of a new file; None: nothing left."""
            while True:
                for job in jobs:
                    if job["next"] < len(job["prim"].samples) and not job["error"]:
                        first, job["next"] = job["next"], job["next"] + a.chunk
                        return job, first
                f, o = next(files, (None, None))
                if f is None:
                    return None
                try:
                    prim = sh.Primaries(f, a.samples)
                    jobs.append({"prim": prim, "out": sh.Output(o, prim, attrs), "next": 0,
                                 "ready": {}, "written": 0, "unknown": 0, "cut": 0, "cpu": 0., "error": ""})
                except (OSError, ValueError) as e:
                    print(f"SKIPPED {f}: {e}", flush=True)
                    failed.append(f)

        def finish():
            """Write what is ready; close the files that are complete or failed."""
            nonlocal total
            for job in list(jobs):
                n, prim = len(job["prim"].samples), job["prim"]
                while job["written"] in job["ready"] and not job["error"]:
                    job["out"].append(job["ready"].pop(job["written"]))
                    job["written"] += a.chunk
                if job["error"]:
                    if not any(j is job for j, _ in running.values()):
                        job["out"].f.close()
                        job["out"].part.unlink(missing_ok=True)
                        print(f"FAILED {prim.path.name}: {job['error']}", flush=True)
                        failed.append(prim.path)
                        jobs.remove(job)
                elif job["written"] >= n:
                    if n:
                        at = job["out"].f.attrs
                        at["smash_config"] = a.used
                        for k in ("End_Time", "Delta_Time"):
                            at[f"smash_{k.lower()}"] = float(
                                re.search(rf"\b{k}:\s*([\d.eE+-]+)", a.used)[1])
                        at["smash_unknown_hadrons"] = job["unknown"]
                        at["smash_cut_hadrons"] = job["cut"]
                    job["out"].close()
                    total += n
                    print(f"{job['out'].path.name}: {n} samples, "
                          f"{job['cpu'] / max(n, 1):.1f} s per sample and core"
                          + (f", {job['unknown']} hadrons unknown to SMASH" if job["unknown"]
                             else ""), flush=True)
                    jobs.remove(job)

        while True:
            while len(running) < a.jobs and (t := next_task()):
                running[pool.submit(task, a, t[0]["prim"], t[1])] = t
            if not running:
                finish()                                # files without samples
                break
            for fut in wait(running, return_when=FIRST_COMPLETED).done:
                job, first = running.pop(fut)
                try:
                    res, unknown, n_cut, s = fut.result()
                    job["ready"][first] = res
                    job["unknown"] += unknown
                    job["cut"] += n_cut
                    job["cpu"] += s
                except Exception as e:                  # noqa: BLE001  the other files go on
                    job["error"] = job["error"] or f"samples from {first}: {e}"
            finish()
    finally:
        for q in list(RUNNING):
            q.terminate()
        pool.shutdown(wait=True, cancel_futures=True)
        for job in locals().get("jobs", []):            # interrupted: nothing half done stays
            job["out"].f.close()
            job["out"].part.unlink(missing_ok=True)
        shutil.rmtree(a.work, ignore_errors=True)
    t = time.time() - t0
    print(f"{total} samples in {t:.0f} s ({3600 * total / t:.0f} per hour)"
          + (f"; {len(failed)} file(s) FAILED" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
