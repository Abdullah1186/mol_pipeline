"""ComputeGeometry, against molecules whose answers are known by hand.

Generated molecules are no use as fixtures here: the point is to check
the measurements, so the geometries are built to order and the expected
numbers worked out from bond_analyze.py or measured once and pinned.

Three of NEW_METRICS.md's suggested fixtures do not behave as the spec
predicts, for reasons that are properties of this codebase rather than
bugs. Each has a test below recording what actually happens:

  * Ideal benzene (all six C-C at 139 pm) is NOT perceived as aromatic.
    build_xae_molecule tests `d < bonds2['C']['C'] + margin2`, which is
    `d < 139`, so every ring bond comes out single. A Kekule geometry
    with alternating 134/147 pm bonds is used instead.
  * One ring atom pushed 0.3 A out of plane reads ~0.13, not ~0.3: the
    best-fit plane tilts to absorb the displacement. PoseBusters' own
    flatness threshold is 0.25 A, so 0.3 A also does not fail the check;
    0.9 A does.
  * Ethane with C-C stretched to 180 pm produces no C-C bond at all
    (180 >= 154 + margin1), so there is no +26 pm deviation to measure.
    The molecule splits into two fragments and `all_atoms_connected`
    catches it. See test_stretched_bond_disappears_rather_than_deviating.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from pipelines.config import FilterFlags, Input, Params
from pipelines.context import RunContext
from pipelines.datasets import atom_encoder_for, info_for
from pipelines.manifest import Manifest
from pipelines.steps import compute_geometry as cg
from pipelines.steps.compute_geometry import (ComputeGeometry, bond_rows,
                                              mol_with_conformer, strain_energy,
                                              summarise, worst_ring_planarity)

RDLogger.DisableLog("rdApp.*")

ENC = atom_encoder_for("qm9")
INFO = info_for("qm9")


def kekule_benzene(displace: float = 0.0, short: float = 1.34,
                   long: float = 1.47):
    """(positions, atom_types) for benzene with alternating bond lengths,
    so this codebase's distance-based perception sees 3 double + 3 single
    bonds and RDKit then perceives the ring as aromatic.

    `displace` pushes one carbon that many angstroms out of the plane.
    """
    pts = [(0.0, 0.0)]
    ang = 0.0
    for k in range(5):
        L = short if k % 2 == 0 else long
        pts.append((pts[-1][0] + L * math.cos(ang), pts[-1][1] + L * math.sin(ang)))
        ang += math.radians(60)
    cx = sum(p[0] for p in pts) / 6
    cy = sum(p[1] for p in pts) / 6
    pts = [(x - cx, y - cy) for x, y in pts]

    pos = [[x, y, 0.0] for x, y in pts]
    types = [ENC["C"]] * 6
    for x, y in pts:                      # one H per carbon, radially out
        r = math.hypot(x, y)
        s = (r + 1.09) / r
        pos.append([x * s, y * s, 0.0])
        types.append(ENC["H"])
    pos[0][2] = displace
    return torch.tensor(pos, dtype=torch.float32), torch.tensor(types)


def ethane(cc: float = 1.54, ch: float = 1.09):
    """Staggered ethane with a settable C-C distance. 1.54 A = 154 pm is
    the bond_analyze reference length."""
    a = math.radians(109.5)
    r, dz = ch * math.sin(a), ch * math.cos(a)   # dz < 0: H leans away
    pos = [[0.0, 0.0, 0.0], [0.0, 0.0, cc]]
    types = [ENC["C"], ENC["C"]]
    for k in range(3):
        t = math.radians(120 * k)
        pos.append([r * math.cos(t), r * math.sin(t), dz])
        types.append(ENC["H"])
    for k in range(3):
        t = math.radians(120 * k + 60)
        pos.append([r * math.cos(t), r * math.sin(t), cc - dz])
        types.append(ENC["H"])
    return torch.tensor(pos, dtype=torch.float32), torch.tensor(types)


def rdkit_benzene(displace: float = 0.0):
    """A genuinely aromatic benzene built by RDKit, for testing the plane
    fit itself without going through distance-based perception."""
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=0xBEEF)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    p = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, Point3D(p.x, p.y, p.z + displace))
    return mol


def make_ctx(tmp: Path, energy_check: bool = False) -> RunContext:
    inp = Input(path="x", dataset="qm9", name="x")
    params = Params(filters=FilterFlags(), inputs=(inp,), output_dir=str(tmp),
                    metrics_csv=str(tmp / "m.csv"), artifacts_dir=str(tmp),
                    geometry_energy_check=energy_check)
    return RunContext(run_id="t", params=params,
                      manifest=Manifest(run_id="t", params_hash="t",
                                        artifacts_dir=tmp),
                      input=inp)


def bonds_like(rows, prefix):
    return [r for r in rows if r["bond_key"].startswith(prefix)]


class PlanarityTest(unittest.TestCase):
    def test_flat_aromatic_ring_reads_zero(self):
        self.assertAlmostEqual(worst_ring_planarity(rdkit_benzene()), 0.0, places=4)
        pos, types = kekule_benzene()
        mol = mol_with_conformer(pos, types, INFO)
        Chem.SanitizeMol(mol)
        self.assertAlmostEqual(worst_ring_planarity(mol), 0.0, places=5)

    def test_displacement_shows_up_but_damped_by_the_plane_fit(self):
        """NEW_METRICS.md expects ~0.3 for a 0.3 A displacement. The
        best-fit plane tilts to absorb it, so the honest answer is about
        0.44x the displacement for a six-ring. Monotonic, which is what
        makes the number usable."""
        got = [worst_ring_planarity(rdkit_benzene(d)) for d in (0.0, 0.1, 0.3, 0.9)]
        self.assertEqual(got, sorted(got))
        self.assertAlmostEqual(got[2], 0.1265, places=3)
        self.assertAlmostEqual(got[3], 0.3261, places=3)
        self.assertLess(got[2], 0.3)   # the spec's expectation, refuted

    def test_no_aromatic_ring_gives_none(self):
        pos, types = ethane()
        mol = mol_with_conformer(pos, types, INFO)
        Chem.SanitizeMol(mol)
        self.assertIsNone(worst_ring_planarity(mol))

    def test_molecule_without_conformer_gives_none(self):
        self.assertIsNone(worst_ring_planarity(Chem.MolFromSmiles("c1ccccc1")))


class BondRowTest(unittest.TestCase):
    def test_ideal_ethane_has_zero_deviations(self):
        rows = bond_rows(*ethane(1.54), INFO, mol_index=0)
        cc = bonds_like(rows, "C-C")
        self.assertEqual(len(cc), 1)
        self.assertAlmostEqual(cc[0]["length_pm"], 154.0, places=2)
        self.assertAlmostEqual(cc[0]["deviation_pm"], 0.0, places=2)
        for r in bonds_like(rows, "C-H"):
            self.assertAlmostEqual(r["deviation_pm"], 0.0, places=2)

    def test_each_bond_appears_exactly_once(self):
        """E is strict lower triangular; a double count would halve every
        per-bond statistic."""
        rows = bond_rows(*ethane(), INFO, 0)
        self.assertEqual(len(rows), 7)          # 1 C-C + 6 C-H
        self.assertEqual(len(bonds_like(rows, "C-C")), 1)
        self.assertEqual(len(bonds_like(rows, "C-H")), 6)

    def test_stretched_bond_within_the_margin_is_measured(self):
        rows = bond_rows(*ethane(1.60), INFO, mol_index=7)
        cc = bonds_like(rows, "C-C")[0]
        self.assertAlmostEqual(cc["length_pm"], 160.0, places=2)
        self.assertAlmostEqual(cc["deviation_pm"], 6.0, places=2)
        self.assertEqual(cc["mol_index"], 7)

    def test_stretched_bond_disappears_rather_than_deviating(self):
        """The limit of this metric, and the reason PoseBusters is also
        run. Bonds come from the same distance thresholds, so a length
        past the margin is not a stretched bond — it is no bond. Single
        bonds can therefore never show a deviation above margin1 = 10 pm.
        NEW_METRICS.md's '180 pm C-C, deviation +26 pm' cannot occur."""
        rows = bond_rows(*ethane(1.80), INFO, 0)
        self.assertEqual(bonds_like(rows, "C-C"), [])
        self.assertEqual(len(rows), 6)          # only the C-H bonds left
        for r in rows:
            self.assertLessEqual(abs(r["deviation_pm"]), 10.0)

    def test_bond_key_is_order_independent(self):
        rows = bond_rows(*ethane(), INFO, 0)
        self.assertEqual({r["bond_key"] for r in rows}, {"C-C 1", "C-H 1"})

    def test_kekule_ring_gives_single_and_double_keys(self):
        rows = bond_rows(*kekule_benzene(), INFO, 0)
        self.assertEqual(len(bonds_like(rows, "C-C 2")), 3)
        self.assertEqual(len(bonds_like(rows, "C-C 1")), 3)


class StrainEnergyTest(unittest.TestCase):
    def test_relaxed_structure_has_no_strain_to_release(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
        AllChem.MMFFOptimizeMolecule(mol)
        relaxed = strain_energy(mol)
        self.assertIsNotNone(relaxed)
        self.assertLess(relaxed, 1.0)

    def test_strained_structure_releases_more_than_a_relaxed_one(self):
        pos, types = ethane(1.60)
        mol = mol_with_conformer(pos, types, INFO)
        Chem.SanitizeMol(mol)
        strained = strain_energy(mol)
        self.assertIsNotNone(strained)
        self.assertGreater(strained, 1.0)

    def test_falls_back_to_uff_when_mmff_has_no_parameters(self):
        calls = []
        real_uff = cg.AllChem.UFFGetMoleculeForceField

        def spy(m, *a, **k):
            calls.append(1)
            return real_uff(m, *a, **k)

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
        with unittest.mock.patch.object(cg.AllChem, "MMFFGetMoleculeProperties",
                                        return_value=None), \
             unittest.mock.patch.object(cg.AllChem, "UFFGetMoleculeForceField", spy):
            got = strain_energy(mol)
        self.assertTrue(calls, "UFF fallback was not reached")
        self.assertIsNotNone(got)

    def test_returns_none_when_no_force_field_fits(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
        with unittest.mock.patch.object(cg.AllChem, "MMFFGetMoleculeProperties",
                                        return_value=None), \
             unittest.mock.patch.object(cg.AllChem, "UFFGetMoleculeForceField",
                                        return_value=None):
            self.assertIsNone(strain_energy(mol))


class SummaryTest(unittest.TestCase):
    def test_percentiles_and_mean(self):
        got = summarise(list(range(101)))
        self.assertEqual(got["n"], 101)
        self.assertAlmostEqual(got["mean"], 50.0)
        for p in (5, 25, 50, 75, 95):
            self.assertAlmostEqual(got[f"p{p}"], float(p))

    def test_nones_and_nans_are_dropped(self):
        got = summarise([1.0, None, float("nan"), 3.0])
        self.assertEqual(got["n"], 2)
        self.assertAlmostEqual(got["mean"], 2.0)

    def test_empty_is_not_an_error(self):
        got = summarise([None, None])
        self.assertEqual(got["n"], 0)
        self.assertIsNone(got["mean"])
        self.assertIsNone(got["p50"])

    def test_mean_alone_would_hide_the_tail(self):
        """Why percentiles are recorded: a healthy-looking mean over a
        bimodal set."""
        got = summarise([0.0] * 90 + [100.0] * 10)
        self.assertAlmostEqual(got["mean"], 10.0)   # looks like a small drift
        self.assertAlmostEqual(got["p50"], 0.0)     # half are perfect
        self.assertAlmostEqual(got["p95"], 100.0)   # and a tenth are ruinous


class StepTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="geomstep_"))
        self.ctx = make_ctx(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_outputs_are_index_aligned(self):
        mols = [kekule_benzene(), ethane(1.54), ethane(1.80)]
        out = ComputeGeometry().execute(self.ctx, molecules=mols)

        for key in ("pb_results", "planarity", "strain_energy"):
            self.assertEqual(len(out[key]), 3, key)
        self.assertAlmostEqual(out["planarity"][0], 0.0, places=5)
        self.assertIsNone(out["planarity"][1])   # ethane: no aromatic ring
        self.assertIsNone(out["planarity"][2])
        self.assertEqual(sorted({r["mol_index"] for r in out["bond_rows"]}), [0, 1, 2])

    def test_posebusters_flags_the_split_molecule(self):
        out = ComputeGeometry().execute(
            self.ctx, molecules=[kekule_benzene(), ethane(1.54), ethane(1.80)])
        self.assertTrue(all(v for v in out["pb_results"][0].values()))
        self.assertTrue(all(v for v in out["pb_results"][1].values()))
        self.assertFalse(out["pb_results"][2]["all_atoms_connected"])

    def test_summary_shape(self):
        out = ComputeGeometry().execute(
            self.ctx, molecules=[kekule_benzene(), ethane(1.54)])
        s = out["geometry_summary"]
        self.assertEqual(s["n_molecules"], 2)
        self.assertFalse(s["energy_check"])
        self.assertEqual(s["posebusters_all_pass_rate"], 1.0)
        self.assertIn("C-C 1", s["bond_deviation_pm_by_key"])
        self.assertIn("C-C 2", s["bond_deviation_pm_by_key"])
        for block in ("planarity_angstrom", "strain_energy_kcal_per_mol",
                      "bond_deviation_pm", "bond_abs_deviation_pm"):
            self.assertEqual(
                sorted(s[block]), sorted(["n", "mean", "p5", "p25", "p50", "p75", "p95"]),
                block)

    def test_energy_check_adds_the_column(self):
        out = ComputeGeometry().execute(make_ctx(self.tmp, energy_check=True),
                                        molecules=[kekule_benzene()])
        self.assertIn("internal_energy", out["pb_results"][0])
        self.assertTrue(out["geometry_summary"]["energy_check"])

    def test_pool_and_serial_agree_element_by_element(self):
        mols = [kekule_benzene(), ethane(1.54), ethane(1.60), ethane(1.80)] * 3
        serial = ComputeGeometry().run(self.ctx, molecules=mols)
        with unittest.mock.patch.object(cg, "POOL_THRESHOLD", 1), \
             unittest.mock.patch.object(cg, "CHUNK", 2):
            pooled = ComputeGeometry().run(self.ctx, molecules=mols)

        self.assertEqual(pooled["pb_results"], serial["pb_results"])
        self.assertEqual(pooled["planarity"], serial["planarity"])
        self.assertEqual(len(pooled["bond_rows"]), len(serial["bond_rows"]))
        for a, b in zip(serial["bond_rows"], pooled["bond_rows"]):
            self.assertEqual(a, b)
        # mol_index must survive chunking, or every row points at the
        # wrong molecule.
        self.assertEqual(sorted({r["mol_index"] for r in pooled["bond_rows"]}),
                         sorted({r["mol_index"] for r in serial["bond_rows"]}))
        self.assertEqual(max(r["mol_index"] for r in pooled["bond_rows"]),
                         len(mols) - 1)

    def test_one_bad_molecule_does_not_kill_the_run(self):
        """~15% of a generated set fails sanitisation; it must come back
        as None rather than taking the run with it."""
        junk = (torch.zeros((3, 3), dtype=torch.float32),
                torch.tensor([ENC["C"], ENC["C"], ENC["C"]]))
        out = ComputeGeometry().execute(self.ctx,
                                        molecules=[kekule_benzene(), junk])
        self.assertEqual(len(out["planarity"]), 2)
        self.assertAlmostEqual(out["planarity"][0], 0.0, places=5)

    def test_progress_is_reported(self):
        seen = []
        self.ctx.progress = lambda stage, done, total: seen.append((stage, done, total))
        mols = [ethane(1.54)] * 3
        ComputeGeometry().run(self.ctx, molecules=mols)
        self.assertEqual(seen[-1], ("compute_geometry", 3, 3))


if __name__ == "__main__":
    unittest.main()
