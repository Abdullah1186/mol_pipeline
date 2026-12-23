"""Fingerprint: ECFP4 bit vectors, one per molecule.

ECFP4 = Morgan radius 2, 2048 bits, built from the canonical SMILES
`Evaluate` already produced. ECFP is a 2D topological fingerprint, so
the 3D coordinates play no part and there is nothing to gain from
rebuilding the molecule.

`fingerprints` is index-aligned with `db_smiles`, with None wherever the
molecule was invalid. The objects stay in memory: `Novelty` consumes them
in the same run, and nothing else needs them on disk yet.

`Novelty` is in fact the *only* consumer anywhere in the repo, and it
returns before touching them when `ctx.params.reference is None`. So
with no reference configured this step would build 2048 bits per valid
molecule for nothing; it short-circuits to all-None instead, mirroring
the guard `Novelty` already has. Anything added later that reads
`fingerprints` must either tolerate None or lift this guard.
"""

from __future__ import annotations

import multiprocessing
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from ..context import RunContext
from ..workers import pool_size
from .base import Step

RADIUS = 2
N_BITS = 2048

# Built once per process. rdFingerprintGenerator, not
# AllChem.GetMorganFingerprintAsBitVect: the latter is deprecated and
# warns on every call.
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)

# Below this many molecules a pool costs more than it saves: starting it
# is a flat ~0.2 s, and the work is only ~36 us/molecule. Measured on
# EDM_qm9 (serial vs pool, 10-core Mac):
#   n=  2,000   0.073s vs 0.206s   0.36x
#   n=  5,000   0.180s vs 0.215s   0.84x
#   n= 10,000   0.361s vs 0.259s   1.39x
#   n= 20,000   0.716s vs 0.335s   2.14x
# Crossover is near 6,000; 10,000 keeps a margin on a slower machine.
# Tests monkeypatch this to force either path.
POOL_THRESHOLD = 10_000

# RDKit only — no torch, no PoseBusters — so a fingerprint worker is far
# cheaper than a geometry one.
WORKER_MB = 250
# Molecules per task handed to a worker. Big enough that the IPC cost
# disappears against the work.
CHUNKSIZE = 500


def fp_from_smiles(smi: str | None):
    """ECFP4 for one canonical SMILES; None if invalid or unparseable.

    Module level so a pool can pickle it.
    """
    if smi is None:
        return None
    mol = Chem.MolFromSmiles(smi)
    return None if mol is None else _GEN.GetFingerprint(mol)


class Fingerprint(Step):
    name = "fingerprint"
    inputs = ("db_smiles",)
    outputs = ("fingerprints",)

    def run(self, ctx: RunContext, *, db_smiles, **_: Any) -> dict[str, Any]:
        n = len(db_smiles)
        # No reference -> Novelty never reads these, and it is the only
        # consumer. Skip the work rather than compute it for nothing.
        if ctx.params.reference is None:
            return {"fingerprints": [None] * n}
        # pool_size returns 1 when the box cannot afford workers (a small
        # container), in which case serial is the only safe path.
        if n >= POOL_THRESHOLD and pool_size(WORKER_MB) > 1:
            fps = self._parallel(ctx, db_smiles)
        else:
            fps = []
            for k, smi in enumerate(db_smiles, start=1):
                fps.append(fp_from_smiles(smi))
                ctx.tick("fingerprint", k, n)
        return {"fingerprints": fps}

    @staticmethod
    def _parallel(ctx: RunContext, db_smiles) -> list:
        """Pool.imap keeps input order, which `Novelty` and every
        per-molecule list downstream rely on."""
        n = len(db_smiles)
        # spawn, not fork: forking a process that has RDKit and torch
        # loaded is not safe on macOS, and fork is unavailable there by
        # default anyway.
        mp = multiprocessing.get_context("spawn")
        fps = []
        n_chunks = max(1, -(-n // CHUNKSIZE))
        with mp.Pool(pool_size(WORKER_MB, n_tasks=n_chunks)) as pool:
            for k, fp in enumerate(
                pool.imap(fp_from_smiles, db_smiles, chunksize=CHUNKSIZE),
                start=1,
            ):
                fps.append(fp)
                ctx.tick("fingerprint", k, n)
        return fps
