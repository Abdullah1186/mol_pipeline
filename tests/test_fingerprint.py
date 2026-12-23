"""Fingerprint step: correctness, and that the pool changes nothing.

The pool path is the risky one — order must survive it, because every
per-molecule list downstream is index-aligned with `db_smiles`.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")  # invalid SMILES are part of the fixture

from pipelines.config import FilterFlags, Input, Params, Reference
from pipelines.context import RunContext
from pipelines.manifest import Manifest
from pipelines.steps import fingerprint as fp_mod
from pipelines.steps.fingerprint import Fingerprint, fp_from_smiles

# Distinct molecules + an invalid entry + a None (RDKit couldn't sanitise).
SMILES = [
    "CCO", "c1ccccc1", "CC(=O)O", "CCN", "C#N", "CC(C)C", "O", "N",
    "C1CCCCC1", "CCOCC", None, "not a smiles", "CCO",
]


# Never loaded: Fingerprint only tests `reference is not None`.
_SENTINEL_REF = Reference(path="unused-by-fingerprint.smiles.json", dataset="qm9")


def make_ctx(tmp: Path, reference: Reference | None = _SENTINEL_REF) -> RunContext:
    """A context with a reference configured by default.

    Fingerprint short-circuits to all-None when `params.reference is
    None`, because Novelty is its only consumer and skips it too. Every
    test about the fingerprints themselves therefore needs a reference
    present; the step only checks that it is not None and never loads
    it, so a path that does not exist is honest here.
    """
    inp = Input(path="x", dataset="qm9", name="x")
    params = Params(filters=FilterFlags(), inputs=(inp,), output_dir=str(tmp),
                    metrics_csv=str(tmp / "m.csv"), artifacts_dir=str(tmp),
                    reference=reference)
    return RunContext(run_id="t", params=params,
                      manifest=Manifest(run_id="t", params_hash="t",
                                        artifacts_dir=tmp),
                      input=inp)


def bits(fp):
    return None if fp is None else list(fp.GetOnBits())


class FingerprintTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fp_"))
        self.ctx = make_ctx(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_is_ecfp4_2048(self):
        """Matches a Morgan r=2/2048 generator built independently."""
        want = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048).GetFingerprint(Chem.MolFromSmiles("CCO"))
        got = fp_from_smiles("CCO")
        self.assertEqual(got.GetNumBits(), 2048)
        self.assertEqual(bits(got), bits(want))
        self.assertEqual(DataStructs.TanimotoSimilarity(got, want), 1.0)

    def test_none_and_unparseable_give_none(self):
        self.assertIsNone(fp_from_smiles(None))
        self.assertIsNone(fp_from_smiles("not a smiles"))

    def test_step_output_is_index_aligned(self):
        out = Fingerprint().execute(self.ctx, db_smiles=SMILES)
        fps = out["fingerprints"]
        self.assertEqual(len(fps), len(SMILES))
        self.assertIsNone(fps[SMILES.index(None)])
        self.assertIsNone(fps[SMILES.index("not a smiles")])
        # Same SMILES at two positions -> same fingerprint.
        self.assertEqual(bits(fps[0]), bits(fps[-1]))
        self.assertNotEqual(bits(fps[0]), bits(fps[1]))

    def test_no_reference_skips_the_work(self):
        """With no reference, Novelty never reads these, so building them
        is 2048 bits per valid molecule spent for nothing."""
        ctx = make_ctx(self.tmp, reference=None)
        out = Fingerprint().execute(ctx, db_smiles=SMILES)
        self.assertEqual(out["fingerprints"], [None] * len(SMILES))

        # ...and the guard is the only reason: same input, reference set.
        with_ref = Fingerprint().execute(self.ctx, db_smiles=SMILES)
        self.assertIsNotNone(with_ref["fingerprints"][0])

    def test_pool_and_serial_agree_element_by_element(self):
        """Order preservation: the whole point of imap over map_async."""
        smiles = SMILES * 40  # 520 entries, order-sensitive
        serial = Fingerprint().run(self.ctx, db_smiles=smiles)["fingerprints"]

        with unittest.mock.patch.object(fp_mod, "POOL_THRESHOLD", 1), \
             unittest.mock.patch.object(fp_mod, "CHUNKSIZE", 7):
            pooled = Fingerprint().run(self.ctx, db_smiles=smiles)["fingerprints"]

        self.assertEqual(len(pooled), len(serial))
        for i, (a, b) in enumerate(zip(serial, pooled)):
            self.assertEqual(bits(a), bits(b), f"mismatch at index {i}")

    def test_pool_is_actually_used_above_threshold(self):
        """Guard against the threshold silently never firing."""
        calls = []
        real = Fingerprint._parallel

        def spy(ctx, db_smiles):
            calls.append(len(db_smiles))
            return real(ctx, db_smiles)

        with unittest.mock.patch.object(fp_mod, "POOL_THRESHOLD", 5), \
             unittest.mock.patch.object(Fingerprint, "_parallel",
                                        staticmethod(spy)):
            Fingerprint().run(self.ctx, db_smiles=SMILES)
        self.assertEqual(calls, [len(SMILES)])

    def test_progress_is_reported(self):
        seen = []
        self.ctx.progress = lambda stage, done, total: seen.append(
            (stage, done, total))
        Fingerprint().run(self.ctx, db_smiles=SMILES)
        self.assertTrue(seen)
        self.assertEqual(seen[-1], ("fingerprint", len(SMILES), len(SMILES)))


if __name__ == "__main__":
    unittest.main()
