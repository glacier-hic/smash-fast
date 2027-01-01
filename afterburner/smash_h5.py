"""
smash_h5 -- between GLACIER's hadron files and SMASH.

* :class:`Primaries`: iSS's undecayed hadrons (``<stem>_hadrons_bulk_{bg,jet}_primary.h5``, written
  with ``--keep-primaries``), sample by sample, as SMASH needs them;
* :func:`write_list`: samples -> the text list SMASH's List modus reads;
* :func:`read_binary`: SMASH's particles_custom.bin -> arrays;
* :class:`Output`: -> a hadron file in GLACIER's layout (pyglacier.hadrons_h5), which its readers
  and the analyses take like any other.

Needs numpy, h5py and hdf5plugin only, not GLACIER.

What is changed on the way in
  mass      SMASH's pole mass: the files' single-precision momenta do not keep it at large
            rapidity.  The energy follows from it, the three-momentum stays.
  position  x and y are shifted by up to 1e-4 fm: iSS puts every hadron at the centre of its surface
            cell, and SMASH refuses more than two hadrons at one point.
  species   hadrons SMASH does not know skip it and are added to its output unchanged.
  forward   hadrons beyond a cut in |eta_s| (:func:`eta_cut`, from End_Time) are left out, here and
            in the output: most of them would only be made, or still interact, after End_Time.
What the output holds
  p, pid    the hadrons at End_Time, after SMASH's final decays.  pi0, eta, Sigma0 and K0 are
            stable: GLACIER's decay level "base", so its readers decay them like iSS's.
  x         where the hadron had its last interaction or was produced (SMASH itself writes the
            positions at End_Time, which are of no use)
  pstat     27, as X-SCAPE's SmashWrapper
"""

from __future__ import annotations

import os
import re
import zlib
from pathlib import Path

import hdf5plugin
import h5py
import numpy as np

__all__ = ["PRIMARY_SUFFIX", "PSTAT", "QUANTITIES", "Primaries", "Output", "output_path",
           "pole_masses", "charge", "eta_s", "eta_complete", "eta_cut", "write_list", "read_binary", "last_positions"]

PRIMARY_SUFFIX = "_primary.h5"
PSTAT = 27
#: what SMASH writes per hadron
QUANTITIES = ("t", "x", "y", "z", "p0", "px", "py", "pz", "pdg", "ncoll", "form_time",
              "time_last_coll")
_RECORD = np.dtype([(q, "<i4" if q in ("pdg", "ncoll") else "<f8") for q in QUANTITIES])
_JITTER = 1e-4          # fm
#: proper time (fm/c) by which 95 % of the collisions are over (Pb+Pb 0-10 %, 5.02 TeV, |eta_s| < 1)
TAU_DONE = 40.
#: units of eta_s kept beyond the complete range, so that its edge has its collision partners
ETA_MARGIN = 1.


def pole_masses(particles_txt):
    """{|pid|: mass} of SMASH's particles.txt."""
    masses = {}
    for line in open(particles_txt, encoding="utf8"):
        col = line.split("#")[0].split()
        if len(col) >= 5:
            masses.update((abs(int(c)), float(col[1])) for c in col[4:])
    return masses


def charge(pid):
    """Electric charge of a hadron from its PDG number."""
    d = [abs(int(pid)) // 10 ** k % 10 for k in (3, 2, 1)]
    q = [0 if k == 0 else 2 if k % 2 == 0 else -1 for k in d]           # in thirds
    if d[0] == 0:                       # meson: the heavier quark is the quark if up-type
        q = [0, q[1], -q[2]] if d[1] % 2 == 0 else [0, -q[1], q[2]]
    return sum(q) // 3 * (1 if pid > 0 else -1)


def eta_s(x):
    """Space-time rapidity of positions (t, x, y, z); infinite outside the light cone."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(np.abs(x[:, 3]) < x[:, 0], x[:, 3] / x[:, 0], np.sign(x[:, 3]))
        return np.arctanh(r)


def eta_complete(end_time):
    """|eta_s| up to which the collisions are over at the lab time End_Time: t = tau cosh(eta_s)."""
    return float(np.arccosh(max(end_time / TAU_DONE, 1.)))


def eta_cut(end_time):
    """|eta_s| up to which hadrons go into SMASH."""
    return eta_complete(end_time) + ETA_MARGIN


class Primaries:
    """The undecayed hadrons of one file; ``counts``: samples per unit (at most ``n_max``)."""

    def __init__(self, path, n_max=0):
        self.path = Path(path)
        with h5py.File(path, "r", locking=False) as f:
            a = self.attrs = dict(f.attrs)
            self.tag = str(a.get("tag", ""))
            if not self.tag.endswith("_primary") or a.get("decayed", False):
                raise ValueError(f"{path}: not a file of undecayed hadrons (tag {self.tag!r})")
            if "x" not in f["hadrons"]:
                raise ValueError(f"{path}: no positions")
            if not a.get("complete", True):
                raise ValueError(f"{path}: not complete (still being written?)")
            self.sample_offsets = f["hadrons/sample_offsets"][:]
            self.unit_offsets = f["hadrons/unit_offsets"][:]
        n = np.diff(self.unit_offsets)
        self.counts = np.minimum(n, n_max) if n_max else n
        #: (row of the sample in the file) of every sample to run, unit by unit
        self.samples = np.concatenate([np.arange(c) + o for c, o in
                                       zip(self.counts, self.unit_offsets)] or [[]]).astype(int)

    def read(self, samples):
        """-> list of (pid, p, x), one per sample (rows of the file)."""
        res = []
        with h5py.File(self.path, "r", locking=False) as f:
            g = f["hadrons"]
            for s in samples:
                r = slice(*self.sample_offsets[s:s + 2])
                res.append((g["pid"][r], g["p"][r].astype(float), g["x"][r].astype(float)))
        return res


def write_list(path, samples, masses, seed):
    """Write the samples, a list of (pid, p, x), as SMASH's input list -> for every sample the
    mask of the hadrons SMASH does not know."""
    rng, unknown = np.random.default_rng(seed), []
    fmt = "%.9g %.9g %.9g %.9g %.6g %.12g %.9g %.9g %.9g %d %d %d\n"
    with open(path, "w") as o:
        o.write("#!OSCAR2013 particle_lists t x y z mass p0 px py pz pdg ID charge\n"
                "# Units: fm fm fm fm GeV GeV GeV GeV GeV none none none\n# smash_h5\n")
        for k, (pid, p, x) in enumerate(samples):
            species = np.unique(pid)
            skip = np.isin(pid, [s for s in species if abs(int(s)) not in masses])
            unknown.append(skip)
            pid, p, x = pid[~skip], p[~skip], x[~skip]
            i = np.searchsorted(species, pid)
            m = np.array([masses.get(abs(int(s)), 0.) for s in species])[i]
            q = np.array([charge(s) for s in species])[i]
            e = np.sqrt(m ** 2 + (p[:, 1:] ** 2).sum(1))
            x[:, 1:3] += rng.uniform(-_JITTER, _JITTER, (len(x), 2))
            o.write(f"# event {k + 1} out {len(pid)}\n")
            o.writelines(fmt % row for row in zip(*x.T, m, e, *p[:, 1:].T, pid, range(len(pid)), q))
            o.write(f"# event {k + 1} end 0 impact   0.000\n")
    return unknown


def read_binary(path):
    """SMASH's custom binary particle output -> one structured array per event."""
    b = open(path, "rb").read()
    if b[:4] != b"SMSH":
        raise ValueError(f"{path}: not a binary SMASH file")
    variant, n = np.frombuffer(b, "<u2", 1, 6)[0], int(np.frombuffer(b, "<u4", 1, 8)[0])
    if variant != 2:
        raise ValueError(f"{path}: format variant {variant}, not 2 (custom quantities)")
    i, events = 12 + n, []
    while i < len(b):
        kind, i = b[i:i + 1], i + 1
        if kind == b"p":
            n = int(np.frombuffer(b, "<u4", 1, i + 8)[0])
            events.append(np.frombuffer(b, _RECORD, n, i + 12))
            i += 12 + n * _RECORD.itemsize
        elif kind == b"f":              # event, ensemble, impact parameter, empty or not
            i += 4 + 4 + 8 + 1
        else:
            raise ValueError(f"{path}: unexpected block {kind!r} at byte {i - 1}")
    return events


def last_positions(h):
    """(N, 4) t, x, y, z of the last interaction, or of the production if there was none."""
    t = np.where(h["ncoll"] > 0, h["time_last_coll"], h["form_time"])
    t = np.where(h["time_last_coll"] > 0, np.maximum(t, h["time_last_coll"]), t)
    dt = t - h["t"]
    return np.column_stack([t] + [h[q] + h[v] / h["p0"] * dt
                                  for q, v in (("x", "px"), ("y", "py"), ("z", "pz"))])


def output_path(primary, folder=None):
    """``<stem>_hadrons_<tag>_primary.h5`` -> ``<stem>_smash_hadrons_<tag>.h5``: GLACIER's readers
    find the files of the stem ``<stem>_smash``."""
    primary = Path(primary)
    m = re.fullmatch(r"(.*)_hadrons_(.+)" + re.escape(PRIMARY_SUFFIX), primary.name)
    if not m:
        raise ValueError(f"{primary}: not named <stem>_hadrons_<tag>{PRIMARY_SUFFIX}")
    return Path(folder or primary.parent) / f"{m[1]}_smash_hadrons_{m[2]}.h5"


class Output:
    """Writes the hadron file of one :class:`Primaries`: into ``<path>.part``, renamed by
    :meth:`close`, so a file with the final name is complete."""

    def __init__(self, path, prim, attrs):
        self.path, self.prim = Path(path), prim
        self.part = self.path.with_name(self.path.name + ".part")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = h5py.File(self.part, "w")
        with h5py.File(prim.path, "r", locking=False) as src:
            for k, v in src.attrs.items():
                if k not in ("keep_primaries", "primaries_of", "iss_decays"):
                    self.f.attrs[k] = v
            for k in src:               # units/, and initiators/ of the jet leg
                if k != "hadrons":
                    src.copy(k, self.f)
        if "units/n_samples" in self.f:
            self.f["units/n_samples"][...] = prim.counts
        a = self.f.attrs
        a["tag"] = prim.tag[:-len("_primary")]
        a["decayed"], a["decay_level"], a["complete"] = True, "base", False
        a["generator"] = str(a.get("generator", "")) + " + SMASH"
        a["primary_file"] = prim.path.name
        for k, v in attrs.items():
            a[k] = v
        g = self.f.create_group("hadrons")
        kw = dict(chunks=True, maxshape=(None,), **hdf5plugin.Blosc(
            cname="zstd", clevel=3, shuffle=hdf5plugin.Blosc.SHUFFLE))
        kw4 = {**kw, "maxshape": (None, 4)}
        self.d = {"pid": g.create_dataset("pid", (0,), "i4", **kw),
                  "pstat": g.create_dataset("pstat", (0,), "i4", **kw),
                  "p": g.create_dataset("p", (0, 4), "f4", **kw4),
                  "x": g.create_dataset("x", (0, 4), "f4", **kw4)}
        self.sizes = []

    def append(self, events):
        """Samples in the order of ``prim.samples``: a list of dicts pid, p, x."""
        new = {k: np.concatenate([e[k] for e in events]) for k in ("pid", "p", "x")}
        new["pstat"] = np.full(len(new["pid"]), PSTAT, np.int32)
        n = sum(self.sizes)
        for k, d in self.d.items():
            d.resize(n + len(new[k]), axis=0)
            d[n:] = new[k]
        self.sizes += [len(e["pid"]) for e in events]

    def close(self):
        if len(self.sizes) != len(self.prim.samples):
            raise RuntimeError(f"{self.path}: {len(self.sizes)} of {len(self.prim.samples)} samples")
        g = self.f["hadrons"]
        g["sample_offsets"] = np.concatenate([[0], np.cumsum(self.sizes, dtype=np.int64)]).astype("i8")
        g["unit_offsets"] = np.concatenate([[0], np.cumsum(self.prim.counts)]).astype("i8")
        self.f.attrs["complete"] = True
        self.f.close()
        os.replace(self.part, self.path)


def seed_of(*keys):
    """A positive 62-bit seed from anything printable, the same on every machine."""
    s = "|".join(map(str, keys)).encode()
    return (zlib.crc32(s) << 30 | zlib.crc32(s[::-1]) & (1 << 30) - 1) or 1
