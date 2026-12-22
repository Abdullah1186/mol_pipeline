"""Loading the reference set novelty is measured against.

Two sources, both allowed in `Reference.path`:

  *.smiles.json  a list of SMILES (nulls for molecules RDKit could not
                 sanitise) — exactly what every pipeline run already
                 writes as <name>_raw.smiles.json. Run the pipeline once
                 over QM9 and point `reference.path` at that file.
  *.db           an ASE database, parsed the same way `Evaluate` does.

Both are canonicalised through RDKit here, so strict novelty compares
like with like even when the file came from somewhere else.

Results are cached per (path, mtime, size): a long-lived Streamlit
process must not keep serving a reference set the user has replaced.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rdkit import Chem

from rdkit_functions import build_molecule, mol2smiles

from .datasets import atom_encoder_for, info_for


def canonical_smiles(mol) -> str | None:
    """Canonical SMILES of the largest fragment, or None if unsanitisable.

    Mirrors the per-molecule logic in `steps/evaluate.py`, including the
    single-fragment shortcut. Kept separate rather than imported because
    that step's behaviour is pinned by the baselines and must not be
    refactored; `tests/test_reference.py` asserts the two agree.
    """
    smi = mol2smiles(mol)
    if smi is not None and len(Chem.rdmolops.GetMolFrags(mol)) > 1:
        frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
        smi = mol2smiles(max(frags, default=mol, key=lambda m: m.GetNumAtoms()))
    return smi


def _stamp(path: str) -> tuple[str, float, int]:
    """Cache key that changes when the file does."""
    st = Path(path).stat()
    return (str(Path(path).resolve()), st.st_mtime, st.st_size)


# The datasets are loaded with remove_h=False, so every SMILES the
# pipeline writes carries explicit hydrogens ("[H]C([H])([H])[H]", not
# "C"). Chem.MolFromSmiles strips them by default, which would rewrite
# every reference string and make strict novelty compare unlike with
# unlike — every molecule would look novel. Keep them.
_PARSER = Chem.SmilesParserParams()
_PARSER.removeHs = False


def _from_smiles_json(path: str) -> list[str]:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of SMILES")
    out = []
    for s in raw:
        if not s or s == "INVALID":   # legacy writers used the string
            continue
        mol = Chem.MolFromSmiles(s, _PARSER)
        if mol is not None:
            out.append(Chem.MolToSmiles(mol))
    return out


def _from_ase_db(path: str, dataset: str) -> list[str]:
    import torch
    from ase.db import connect

    enc, info = atom_encoder_for(dataset), info_for(dataset)
    out = []
    with connect(path) as db:
        for row in db.select():
            atoms = row.toatoms()
            mol = build_molecule(
                torch.tensor(atoms.positions, dtype=torch.float32),
                torch.tensor([enc[s] for s in atoms.get_chemical_symbols()]),
                info,
            )
            smi = canonical_smiles(mol)
            if smi is not None:
                out.append(smi)
    return out


def _load(path: str, dataset: str) -> list[str]:
    if path.endswith(".json"):
        return _from_smiles_json(path)
    if path.endswith(".db"):
        return _from_ase_db(path, dataset)
    raise ValueError(f"{path}: reference must be a *.smiles.json or an ASE *.db")


@lru_cache(maxsize=4)
def _smiles_cached(stamp, dataset: str) -> frozenset[str]:
    return frozenset(_load(stamp[0], dataset))


def reference_smiles(path: str, dataset: str = "qm9") -> frozenset[str]:
    """Canonical SMILES of the reference set. Cached per file version."""
    return _smiles_cached(_stamp(path), dataset)


@dataclass(frozen=True)
class ReferenceFingerprints:
    """Fingerprints for the Tanimoto scan.

    `subsampled` says whether `fps` is all of the reference or a sample
    of it, so a near-duplicate rate computed from it is never mistaken
    for exact.
    """
    fps: tuple
    n_total: int          # distinct canonical SMILES in the reference
    n_used: int           # how many were fingerprinted
    subsampled: bool
    seed: int


@lru_cache(maxsize=4)
def _fps_cached(stamp, dataset: str, max_molecules: int | None,
                seed: int) -> ReferenceFingerprints:
    from .steps.fingerprint import fp_from_smiles

    smiles = sorted(_smiles_cached(stamp, dataset))  # sorted: sample is reproducible
    n_total = len(smiles)
    subsampled = max_molecules is not None and n_total > max_molecules
    if subsampled:
        smiles = random.Random(seed).sample(smiles, max_molecules)
    fps = tuple(fp for fp in map(fp_from_smiles, smiles) if fp is not None)
    return ReferenceFingerprints(fps=fps, n_total=n_total, n_used=len(fps),
                                 subsampled=subsampled, seed=seed)


def reference_fingerprints(path: str, dataset: str = "qm9",
                           max_molecules: int | None = 20000,
                           seed: int = 0) -> ReferenceFingerprints:
    """ECFP4 for the reference set, subsampled to `max_molecules`.

    The sample is drawn from the sorted SMILES with a fixed seed, so the
    same reference file always yields the same sample.
    """
    return _fps_cached(_stamp(path), dataset, max_molecules, seed)


def clear_cache() -> None:
    """Drop cached reference sets (tests, and long-lived processes)."""
    _smiles_cached.cache_clear()
    _fps_cached.cache_clear()
