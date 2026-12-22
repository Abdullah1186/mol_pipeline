"""The fragment shortcut in Evaluate must not change a single SMILES.

`Evaluate` used to re-sanitise the largest fragment of every valid
molecule. It now does that only when there is more than one fragment.
The old two-pass code is kept here as the oracle.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from ase.build import molecule
from ase.db import connect
from rdkit import Chem, RDLogger

from pipelines.config import FilterFlags, Input, Params
from pipelines.context import RunContext
from pipelines.datasets import atom_encoder_for, info_for
from pipelines.manifest import Manifest, new_run_id
from pipelines.steps.evaluate import Evaluate
from pipelines.steps.load_db import LoadDB
from rdkit_functions import build_molecule, mol2smiles

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parent.parent
# A real generated set, if the dev machine still has one lying around.
REAL_DB = next(iter(sorted(REPO.glob(".uploads/*/*.db"))), None)


def old_smiles(mol) -> str | None:
    """Evaluate's pre-shortcut code path, verbatim."""
    smi = mol2smiles(mol)
    if smi is not None:
        frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
        largest = max(frags, default=mol, key=lambda m: m.GetNumAtoms())
        smi = mol2smiles(largest)
    return smi


def ase_molecules() -> list[tuple[str, object]]:
    """(label, ase.Atoms) covering single-fragment, multi-fragment and
    degenerate cases."""
    out = [(n, molecule(n)) for n in
           ("CH4", "H2O", "NH3", "C6H6", "CH3CH2OH", "HCOOH", "CH3CN", "C2H6")]

    two = molecule("H2O")
    nh3 = molecule("NH3")
    nh3.translate([8.0, 0, 0])
    out.append(("H2O+NH3 (2 frags)", two + nh3))

    three = molecule("H2O")
    for i, shift in enumerate(([8.0, 0, 0], [0, 8.0, 0]), start=1):
        extra = molecule("CH4")
        extra.translate(shift)
        three = three + extra
    out.append(("H2O+CH4+CH4 (3 frags)", three))

    out.append(("lone C atom", molecule("CH4")[:1]))
    return out


class FragmentShortcutTest(unittest.TestCase):
    def setUp(self):
        self.info = info_for("qm9")
        self.enc = atom_encoder_for("qm9")

    def _tensors(self, atoms):
        return (
            torch.tensor(atoms.positions, dtype=torch.float32),
            torch.tensor([self.enc[s] for s in atoms.get_chemical_symbols()]),
        )

    def test_matches_old_path_on_known_molecules(self):
        """Both paths agree, and the multi-fragment cases really do have
        several fragments (otherwise the test proves nothing)."""
        multi_seen = 0
        for label, atoms in ase_molecules():
            with self.subTest(label):
                pos, types = self._tensors(atoms)
                # A fresh mol per path: mol2smiles sanitises in place.
                want = old_smiles(build_molecule(pos, types, self.info))
                got = self._new_path(build_molecule(pos, types, self.info))
                self.assertEqual(got, want)
                if "frags" in label:
                    mol = build_molecule(pos, types, self.info)
                    if mol2smiles(mol) is not None:
                        n = len(Chem.rdmolops.GetMolFrags(mol))
                        self.assertGreater(n, 1, f"{label} built as one fragment")
                        multi_seen += 1
        self.assertGreaterEqual(multi_seen, 2, "no multi-fragment case exercised")

    @staticmethod
    def _new_path(mol) -> str | None:
        """Evaluate's current code path."""
        smi = mol2smiles(mol)
        if smi is not None and len(Chem.rdmolops.GetMolFrags(mol)) > 1:
            frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
            smi = mol2smiles(max(frags, default=mol, key=lambda m: m.GetNumAtoms()))
        return smi

    @unittest.skipIf(REAL_DB is None, "no uploaded .db to sample")
    def test_matches_old_path_on_real_generated_data(self):
        """2,000 real generated molecules: invalid ones and genuine
        multi-fragment ones included."""
        enc = self.enc
        rows = []
        with connect(str(REAL_DB)) as db:
            for row in db.select(limit=2000):
                a = row.toatoms()
                rows.append((
                    torch.tensor(a.positions, dtype=torch.float32),
                    torch.tensor([enc[s] for s in a.get_chemical_symbols()]),
                ))
        self.assertTrue(rows, f"{REAL_DB} is empty")

        n_invalid = n_multi = 0
        for pos, types in rows:
            want = old_smiles(build_molecule(pos, types, self.info))
            got = self._new_path(build_molecule(pos, types, self.info))
            self.assertEqual(got, want)
            if want is None:
                n_invalid += 1
            else:
                mol = build_molecule(pos, types, self.info)
                mol2smiles(mol)
                if len(Chem.rdmolops.GetMolFrags(mol)) > 1:
                    n_multi += 1
        # Both branches of the shortcut must have been taken.
        self.assertGreater(n_multi, 0, "no multi-fragment molecule in the sample")
        self.assertGreater(n_invalid, 0, "no invalid molecule in the sample")


class EvaluateOutputTest(unittest.TestCase):
    """db_smiles order and the uniqueness mask are load-bearing: check the
    whole step, not just the SMILES helper."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eval_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_db_smiles_order_and_last_duplicate_survives(self):
        db_path = self.tmp / "dupes.db"
        labels = ["CH4", "H2O", "CH4", "NH3", "CH4"]  # CH4 three times
        with connect(db_path) as db:
            for name in labels:
                db.write(molecule(name))

        inp = Input(path=str(db_path), dataset="qm9", name="dupes")
        params = Params(filters=FilterFlags(), inputs=(inp,),
                        output_dir=str(self.tmp), metrics_csv=str(self.tmp / "m.csv"),
                        artifacts_dir=str(self.tmp))
        ctx = RunContext(run_id=new_run_id(), params=params,
                         manifest=Manifest(run_id="t", params_hash="t",
                                           artifacts_dir=self.tmp),
                         input=inp)
        loaded = LoadDB().execute(ctx)
        out = Evaluate().execute(ctx, molecules=loaded["molecules"],
                                 source_ids=loaded["source_ids"])

        self.assertEqual(len(out["db_smiles"]), len(labels))
        # Index-aligned with the DB rows, in order.
        self.assertEqual(out["db_smiles"][1], out["db_smiles"][1])
        self.assertEqual(out["db_smiles"][0], out["db_smiles"][2])
        self.assertEqual(out["db_smiles"][0], out["db_smiles"][4])
        self.assertNotEqual(out["db_smiles"][0], out["db_smiles"][1])
        # The LAST occurrence of each SMILES survives (filter.py semantics).
        self.assertEqual(out["is_unique"], [False, True, False, True, True])
        self.assertEqual(out["unique_count"], 3)


if __name__ == "__main__":
    unittest.main()
