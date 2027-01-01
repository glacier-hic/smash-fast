"""python afterburner/test_afterburner.py -- converter and driver on a small made-up file (needs the
SMASH of setup_env.sh; the first time it makes its tables, ~30 s)."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smash_h5 as sh  # noqa: E402

MASSES = sh.pole_masses(HERE.parent / "input" / "particles.txt")
UNKNOWN = 990               # a pomeron: no SMASH particle


def primaries(path, units=2, samples=3, n=60):
    """A hot spot of pions, rhos and nucleons, and one particle SMASH does not know per sample."""
    rng = np.random.default_rng(1)
    total = units * samples * n
    pid = rng.choice([211, -211, 111, 113, 213, 2212, -2212, 2224], total)
    pid[::n] = UNKNOWN
    mom = rng.normal(0, .3, (total, 3))
    m = np.array([MASSES.get(abs(i), 1.) for i in pid])
    with h5py.File(path, "w") as f:
        f.attrs.update(tag="bulk_bg_primary", decayed=False, complete=True, source_uuid="test")
        f["hadrons/pid"] = pid.astype("i4")
        f["hadrons/pstat"] = np.full(total, 11, "i4")
        f["hadrons/p"] = np.column_stack([np.sqrt(m ** 2 + (mom ** 2).sum(1)), mom]).astype("f4")
        f["hadrons/x"] = np.column_stack([np.full(total, 5.), rng.normal(0, 2, (total, 3))]
                                         ).astype("f4")
        f["hadrons/sample_offsets"] = np.arange(units * samples + 1) * n
        f["hadrons/unit_offsets"] = np.arange(units + 1) * samples
        f["units/unit"], f["units/n_samples"] = np.arange(units), np.full(units, samples)


class Converter(unittest.TestCase):
    def test_charge(self):
        for pid, q in {211: 1, -211: -1, 111: 0, 321: 1, 311: 0, 411: 1, 431: 1, 521: 1, 511: 0,
                       9000211: 1, 10213: 1, 2212: 1, 2112: 0, -2212: -1, 2224: 2, 1114: -1,
                       3122: 0, 3112: -1, 3222: 1, 3312: -1, 3334: -1, 4122: 1}.items():
            self.assertEqual(sh.charge(pid), q, pid)

    def test_output_path(self):
        self.assertEqual(sh.output_path("a/b_1_hadrons_bulk_jet_primary.h5", "c"),
                         Path("c/b_1_smash_hadrons_bulk_jet.h5"))
        self.assertRaises(ValueError, sh.output_path, "a/b_1_hadrons_bulk_jet.h5")


class EtaCut(unittest.TestCase):
    def test_numbers(self):
        self.assertAlmostEqual(sh.eta_complete(200), 2.29, 2)
        self.assertAlmostEqual(sh.eta_cut(200), 3.29, 2)
        self.assertEqual(sh.eta_cut(10), 1)                 # shorter than the collisions take
        x = np.array([[np.cosh(1.5), 0, 0, -np.sinh(1.5)], [1, 0, 0, 2], [1, 0, 0, 0]])
        np.testing.assert_allclose(sh.eta_s(x), [-1.5, np.inf, 0])

    def test_end_time(self):
        import run_afterburner as ra
        for options, t in ([], 200), (["--end-time", "70"], 70), (
                ["--end-time", "70", "-c", "General: {End_Time: 90.5}"], 90.5):
            self.assertEqual(ra.end_time(ra.options(["x", *options])), t)


class Driver(unittest.TestCase):
    def test_eta_cut(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "x_hadrons_bulk_bg_primary.h5"
            primaries(src, units=1, samples=2)
            q = self.run_it(src, d / "out", "--eta-cut", "0.3")     # the last one counts
            self.assertEqual(q.returncode, 0, q.stdout + q.stderr)
            with h5py.File(src) as s, h5py.File(d / "out" / "x_smash_hadrons_bulk_bg.h5") as o:
                keep = np.abs(sh.eta_s(s["hadrons/x"][:].astype(float))) < .3
                self.assertTrue(0 < keep.sum() < len(keep))
                self.assertEqual(o.attrs["smash_cut_hadrons"], (~keep).sum())
                self.assertEqual(o.attrs["smash_eta_cut"], .3)
                np.testing.assert_allclose(o["hadrons/p"][:].astype(float).sum(0),
                                           s["hadrons/p"][:].astype(float)[keep].sum(0), atol=2e-3)

    def run_it(self, folder, out, *options):
        return subprocess.run([sys.executable, HERE / "run_afterburner.py", folder, "--out", out,
                               "--end-time", "50", "--eta-cut", "off", *options], capture_output=True, text=True)

    def test_file(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "in").mkdir()
            src = d / "in" / "x_hadrons_bulk_bg_primary.h5"
            primaries(src)
            # the same hadrons whatever the number of processes
            for out, options in ("a", ["-j", "3"]), ("b", ["-j", "1"]):
                t0 = time.time()
                q = self.run_it(d / "in", d / out, "--chunk", "2", "--samples", "2", *options)
                self.assertEqual(q.returncode, 0, q.stdout + q.stderr)
            # the second time the tables are there (making them takes ~30 s per process)
            self.assertLess(time.time() - t0, 20)
            self.assertIn("0 file(s) to do, 1 done", self.run_it(d / "in", d / "a").stdout)
            a, b = (h5py.File(d / k / "x_smash_hadrons_bulk_bg.h5") for k in "ab")
            with a, b, h5py.File(src) as s:
                self.assertEqual(a.attrs["tag"], "bulk_bg")
                self.assertEqual(a.attrs["decay_level"], "base")
                self.assertEqual((a.attrs["smash_end_time"], a.attrs["smash_delta_time"]), (50, 1))
                self.assertEqual(a.attrs["smash_unknown_hadrons"], 4)
                self.assertTrue(a.attrs["complete"])
                self.assertEqual(list(a["hadrons/unit_offsets"]), [0, 2, 4])
                self.assertEqual(list(a["units/n_samples"]), [2, 2])
                for k in ("pid", "p", "x", "sample_offsets"):
                    np.testing.assert_array_equal(a["hadrons"][k], b["hadrons"][k])
                pid = a["hadrons/pid"][:]
                self.assertFalse(np.isin(pid, [113, 213, 2224]).any())      # all decayed
                self.assertEqual((pid == UNKNOWN).sum(), 4)
                so, si = a["hadrons/sample_offsets"][:], s["hadrons/sample_offsets"][:]
                for k, row in enumerate((0, 1, 3, 4)):      # momentum and energy, per sample
                    np.testing.assert_allclose(
                        a["hadrons/p"][so[k]:so[k + 1]].astype(float).sum(0),
                        s["hadrons/p"][si[row]:si[row + 1]].astype(float).sum(0), atol=2e-3)


if __name__ == "__main__":
    unittest.main()
