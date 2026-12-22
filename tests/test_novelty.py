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
