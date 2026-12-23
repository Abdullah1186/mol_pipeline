"""Reference loading and the Novelty step."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from ase.build import molecule
from ase.db import connect
from rdkit import RDLogger

from pipelines import reference as ref_mod
from pipelines.config import FilterFlags, Input, Params, Reference
from pipelines.context import RunContext
from pipelines.datasets import atom_encoder_for, info_for
from pipelines.manifest import Manifest, new_run_id
from pipelines.reference import (canonical_smiles, reference_fingerprints,
                                 reference_smiles)
from pipelines.steps.evaluate import Evaluate
from pipelines.steps.fingerprint import Fingerprint
from pipelines.steps.load_db import LoadDB
from pipelines.steps.novelty import Novelty
from rdkit_functions import build_molecule

RDLogger.DisableLog("rdApp.*")

# Two disjoint groups of molecules ASE can build.
GROUP_A = ["CH4", "H2O", "NH3", "CH3CH2OH"]
GROUP_B = ["C6H6", "CH3CN", "HCOOH", "C2H6"]


def write_db(path: Path, names: list[str]) -> Path:
    with connect(path) as db:
        for n in names:
            db.write(molecule(n))
    return path


def smiles_of(names: list[str]) -> list[str]:
    enc, info = atom_encoder_for("qm9"), info_for("qm9")
    out = []
    for n in names:
        a = molecule(n)
        mol = build_molecule(
            torch.tensor(a.positions, dtype=torch.float32),
            torch.tensor([enc[s] for s in a.get_chemical_symbols()]), info)
        out.append(canonical_smiles(mol))
    return out


class ReferenceLoaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ref_"))
        ref_mod.clear_cache()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        ref_mod.clear_cache()

    def test_db_and_smiles_json_agree(self):
        db = write_db(self.tmp / "ref.db", GROUP_A)
        js = self.tmp / "ref.smiles.json"
        js.write_text(json.dumps(smiles_of(GROUP_A) + [None, "INVALID"]))
        self.assertEqual(reference_smiles(str(db)), reference_smiles(str(js)))
        self.assertEqual(len(reference_smiles(str(js))), len(set(smiles_of(GROUP_A))))

    def test_canonical_smiles_matches_evaluate(self):
        """The loader must canonicalise exactly as Evaluate does, or
        strict novelty compares unlike with unlike."""
        db = write_db(self.tmp / "both.db", GROUP_A + GROUP_B)
        inp = Input(path=str(db), dataset="qm9", name="both")
        ctx = _ctx(self.tmp, inp)
        loaded = LoadDB().execute(ctx)
        out = Evaluate().execute(ctx, molecules=loaded["molecules"],
                                 source_ids=loaded["source_ids"])
        from_evaluate = {s for s in out["db_smiles"] if s is not None}
        self.assertEqual(reference_smiles(str(db)), frozenset(from_evaluate))

    def test_cache_invalidates_when_file_changes(self):
        js = self.tmp / "ref.smiles.json"
        js.write_text(json.dumps(smiles_of(GROUP_A)))
        first = reference_smiles(str(js))
        js.write_text(json.dumps(smiles_of(GROUP_B)))
        self.assertNotEqual(reference_smiles(str(js)), first)

    def test_subsample_is_capped_and_reproducible(self):
        js = self.tmp / "ref.smiles.json"
        js.write_text(json.dumps(smiles_of(GROUP_A + GROUP_B)))
        a = reference_fingerprints(str(js), "qm9", max_molecules=3)
        self.assertTrue(a.subsampled)
        self.assertEqual(a.n_used, 3)
        self.assertEqual(a.n_total, len(set(smiles_of(GROUP_A + GROUP_B))))
        ref_mod.clear_cache()
        b = reference_fingerprints(str(js), "qm9", max_molecules=3)
        self.assertEqual([list(f.GetOnBits()) for f in a.fps],
                         [list(f.GetOnBits()) for f in b.fps])
        full = reference_fingerprints(str(js), "qm9", max_molecules=None)
        self.assertFalse(full.subsampled)

    def test_rejects_unknown_extension(self):
        bad = self.tmp / "ref.txt"
        bad.write_text("CCO")
        with self.assertRaises(ValueError):
            reference_smiles(str(bad))


def _ctx(tmp: Path, inp: Input, reference: Reference | None = None) -> RunContext:
    params = Params(filters=FilterFlags(), inputs=(inp,), output_dir=str(tmp),
                    metrics_csv=str(tmp / "m.csv"), artifacts_dir=str(tmp),
                    reference=reference)
    return RunContext(run_id=new_run_id(), params=params,
                      manifest=Manifest(run_id="t", params_hash="t",
                                        artifacts_dir=tmp),
                      input=inp)


class NoveltyStepTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nov_"))
        ref_mod.clear_cache()
        self.gen_db = write_db(self.tmp / "gen.db", GROUP_A)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        ref_mod.clear_cache()

    def _run(self, reference: Reference | None):
        inp = Input(path=str(self.gen_db), dataset="qm9", name="gen")
        ctx = _ctx(self.tmp, inp, reference)
        loaded = LoadDB().execute(ctx)
        ev = Evaluate().execute(ctx, molecules=loaded["molecules"],
                                source_ids=loaded["source_ids"])
        fps = Fingerprint().execute(ctx, db_smiles=ev["db_smiles"])
        out = Novelty().execute(
            ctx, db_smiles=ev["db_smiles"], is_valid=ev["is_valid"],
            is_unique=ev["is_unique"], fingerprints=fps["fingerprints"])
        return ev, out

    def _ref_json(self, names: list[str]) -> Reference:
        p = self.tmp / f"ref_{'_'.join(names)}.smiles.json"
        p.write_text(json.dumps(smiles_of(names)))
        return Reference(path=str(p), dataset="qm9")

    def test_reference_containing_the_input_gives_zero(self):
        _, out = self._run(self._ref_json(GROUP_A))
        self.assertEqual(out["novel_count"], 0)
        self.assertEqual(out["novelty"], 0.0)
        self.assertFalse(any(out["is_novel"]))
        # Every one is an exact match, so Tanimoto is 1.0 and all are
        # near-duplicates too.
        self.assertEqual([t for t in out["max_ref_tanimoto"] if t is not None],
                         [1.0] * len(GROUP_A))
        self.assertEqual(out["near_dup_count"], len(GROUP_A))
        self.assertEqual(out["near_dup_fraction"], 1.0)

    def test_disjoint_reference_gives_one(self):
        ev, out = self._run(self._ref_json(GROUP_B))
        self.assertEqual(out["novelty"], 1.0)
        self.assertEqual(out["novel_count"], sum(ev["is_unique"]))
        self.assertTrue(all(out["is_novel"][i] for i, u in
                            enumerate(ev["is_unique"]) if u))
        self.assertEqual(out["near_dup_count"], 0)
        for t in out["max_ref_tanimoto"]:
            if t is not None:
                self.assertLess(t, 0.9)

    def test_no_reference_is_all_zero(self):
        ev, out = self._run(None)
        n = len(ev["db_smiles"])
        self.assertEqual(out["novel_count"], 0)
        self.assertEqual(out["novelty"], 0.0)
        self.assertEqual(out["near_dup_count"], 0)
        self.assertEqual(out["near_dup_fraction"], 0.0)
        self.assertEqual(out["is_novel"], [False] * n)
        self.assertEqual(out["max_ref_tanimoto"], [None] * n)

    def test_novelty_never_exceeds_one_with_duplicates(self):
        """The bug the spec's formula would have introduced: novel_count
        counted over all valid molecules, divided by unique_count."""
        dupes = write_db(self.tmp / "dupes.db", GROUP_A * 5)
        inp = Input(path=str(dupes), dataset="qm9", name="dupes")
        ctx = _ctx(self.tmp, inp, self._ref_json(GROUP_B))
        loaded = LoadDB().execute(ctx)
        ev = Evaluate().execute(ctx, molecules=loaded["molecules"],
                                source_ids=loaded["source_ids"])
        fps = Fingerprint().execute(ctx, db_smiles=ev["db_smiles"])
        out = Novelty().execute(
            ctx, db_smiles=ev["db_smiles"], is_valid=ev["is_valid"],
            is_unique=ev["is_unique"], fingerprints=fps["fingerprints"])

        self.assertEqual(len(ev["db_smiles"]), len(GROUP_A) * 5)
        self.assertEqual(sum(ev["is_unique"]), len(GROUP_A))
        self.assertLessEqual(out["novelty"], 1.0)
        self.assertEqual(out["novelty"], 1.0)
        self.assertEqual(out["novel_count"], sum(out["is_novel"]))
        self.assertEqual(out["novel_count"], len(GROUP_A))

    # --- coverage: the column maxima of the same matrix ---------------
    def test_coverage_matches_a_brute_force_column_max(self):
        """The accumulator pinned against a naive full-matrix reduction.

        This is the test that matters: `max_gen_tanimoto` is built
        incrementally with np.maximum as the rows are produced, so a
        slip there would be invisible in every other assertion.
        """
        from rdkit import DataStructs

        ref = self._ref_json(GROUP_A[:2] + GROUP_B)
        ev, out = self._run(ref)
        ref_fps = reference_fingerprints(ref.path, ref.dataset,
                                         ref.max_molecules)
        fps = Fingerprint().run(
            _ctx(self.tmp, Input(path=str(self.gen_db), dataset="qm9",
                                 name="gen"), ref),
            db_smiles=ev["db_smiles"])["fingerprints"]

        # The same population the step scans: valid, unique, fingerprinted.
        todo = [i for i in range(len(ev["db_smiles"]))
                if ev["is_valid"][i] and ev["is_unique"][i]
                and fps[i] is not None]
        matrix = [DataStructs.BulkTanimotoSimilarity(fps[i], list(ref_fps.fps))
                  for i in todo]
        want = [max(col) for col in zip(*matrix)]

        self.assertEqual(len(out["max_gen_tanimoto"]), len(want))
        for j, (got, exp) in enumerate(zip(out["max_gen_tanimoto"], want)):
            self.assertAlmostEqual(got, exp, places=12, msg=f"column {j}")

    def test_vector_lengths_are_the_two_different_denominators(self):
        """Fidelity is per generated molecule, coverage per reference one.
        Mixing them up is the easy mistake these plots could make."""
        # A reference deliberately a different size from the generated
        # set (8 vs 4), so a swapped length cannot pass by coincidence.
        ref = self._ref_json(GROUP_A + GROUP_B)
        ev, out = self._run(ref)
        ref_fps = reference_fingerprints(ref.path, ref.dataset,
                                         ref.max_molecules)
        self.assertEqual(len(out["max_ref_tanimoto"]), len(ev["db_smiles"]))
        self.assertEqual(len(out["max_gen_tanimoto"]), len(ref_fps.fps))
        self.assertNotEqual(len(out["max_ref_tanimoto"]),
                            len(out["max_gen_tanimoto"]))

    def test_coverage_is_stable_across_sample_sizes_and_near_dup_is_not(self):
        """The asymmetry, on a fixture where every reference molecule has
        an exact generated neighbour.

        Coverage is a max over the *generated* set, which is fixed, so
        shrinking the reference sample does not move it. Near-duplication
        is a max over the *reference* set, so it does.
        """
        # Reference = the generated set plus molecules it does not contain.
        # Every reference molecule drawn from GROUP_A is covered exactly;
        # the GROUP_B ones never are.
        ref_all = self._ref_json(GROUP_A + GROUP_B)
        _, big = self._run(replace(ref_all, max_molecules=None))
        self.assertEqual(big["coverage_fraction"],
                         len(GROUP_A) / len(GROUP_A + GROUP_B))

        # Shrink the sample. Each reference molecule's coverage value is a
        # max over the *generated* set, which did not change, so every
        # value in the smaller run must be one the full run also produced.
        ref_mod.clear_cache()
        _, small = self._run(replace(ref_all, max_molecules=4))
        self.assertEqual(len(small["max_gen_tanimoto"]), 4)
        full_vals = list(big["max_gen_tanimoto"])
        for v in small["max_gen_tanimoto"]:
            self.assertTrue(
                any(abs(v - w) < 1e-12 for w in full_vals),
                f"coverage value {v} appeared only in the subsampled run")

        # Near-duplication, by contrast, is a max over the *reference*
        # set, so shrinking the sample moves it. Counts, not fractions:
        # the denominator (unique_count) is the same either way.
        self.assertLess(small["near_dup_count"], big["near_dup_count"])
        self.assertEqual(big["near_dup_count"], len(GROUP_A))

    def test_hoisting_left_fidelity_unchanged(self):
        """The numpy rewrite must not move max_ref_tanimoto: an exact
        reference match is 1.0 and a disjoint one is below threshold."""
        _, same = self._run(self._ref_json(GROUP_A))
        self.assertEqual([t for t in same["max_ref_tanimoto"] if t is not None],
                         [1.0] * len(GROUP_A))
        ref_mod.clear_cache()
        _, other = self._run(self._ref_json(GROUP_B))
        for t in other["max_ref_tanimoto"]:
            if t is not None:
                self.assertGreaterEqual(t, 0.0)
                self.assertLess(t, 0.9)

    def test_no_reference_gives_empty_coverage(self):
        _, out = self._run(None)
        self.assertEqual(out["max_gen_tanimoto"], [])
        self.assertEqual(out["coverage_count"], 0)
        self.assertEqual(out["coverage_fraction"], 0.0)

    def test_threshold_moves_the_near_duplicate_count(self):
        """max_ref_tanimoto is continuous, so the threshold can be varied
        after the fact."""
        ref = self._ref_json(GROUP_A)
        _, strict = self._run(replace(ref, tanimoto_threshold=1.01))
        _, loose = self._run(replace(ref, tanimoto_threshold=0.5))
        self.assertEqual(strict["near_dup_count"], 0)
        self.assertEqual(loose["near_dup_count"], len(GROUP_A))
        self.assertEqual(strict["max_ref_tanimoto"], loose["max_ref_tanimoto"])


if __name__ == "__main__":
    unittest.main()
