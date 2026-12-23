"""Typed view of params.yaml.

Loading config is split from using it: the rest of the pipeline takes a
Params object, never reads the YAML file directly.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import yaml


@dataclass(frozen=True)
class FilterFlags:
    """Which criteria to AND together when deciding which molecules survive.

    - valid:          keep only molecules whose RDKit-sanitised SMILES is non-None
    - unique:         among valid mols, keep the first occurrence of each SMILES
                      (requires valid=True; meaningless otherwise)
    - even_electrons: drop molecules whose sum of atomic numbers is odd
    - novel:          keep only molecules absent from the reference set
                      (exact canonical-SMILES match)

    `novel` needs a configured `Params.reference`: `Novelty` runs at step
    3c, before `apply_filters` at step 4, but with no reference it
    returns `is_novel` all-False, so filtering on it would delete every
    molecule. The UI keeps the checkbox disabled until a reference path
    is given; on the CLI, setting `filters.novel` without a
    `reference:` block is a user error that empties the output DB.
    """
    valid: bool = True
    unique: bool = True
    even_electrons: bool = False
    novel: bool = False

    def applied_label(self) -> str:
        """Comma-joined names of the active filters, for the CSV row."""
        parts = []
        if self.valid: parts.append("valid")
        if self.unique: parts.append("unique")
        if self.even_electrons: parts.append("even_e")
        if self.novel: parts.append("novel")
        return ",".join(parts) if parts else "none"


@dataclass(frozen=True)
class Input:
    """One source DB the pipeline should process.

    - path:    absolute path to the source ASE .db
    - dataset: which dataset_info to use ('qm9' or 'drugs') — picks the
               atom encoder and odd-e atomic-number table
    - name:    label used in the CSV row and in output filenames
    """
    path: str
    dataset: str
    name: str


@dataclass(frozen=True)
class Reference:
    """Reference set novelty is measured against.

    - path:               an ASE .db, or a *.smiles.json written by an
                          earlier run (cheaper: no re-parse of the DB)
    - dataset:            which atom encoder to use when path is a .db
    - tanimoto_threshold: at or above this, a molecule counts as a
                          near-duplicate of the reference
    - max_molecules:      cap on reference molecules used for the
                          Tanimoto scan, subsampled with a fixed seed;
                          None means use all of them
    """
    path: str
    dataset: str = "qm9"
    tanimoto_threshold: float = 0.9
    max_molecules: int | None = 20000


@dataclass(frozen=True)
class Params:
    filters: FilterFlags
    inputs: tuple[Input, ...]
    output_dir: str
    metrics_csv: str
    artifacts_dir: str
    reference: Reference | None = None   # None -> novelty fields stay 0
    geometry: bool = True                # the slow step; off for quick runs
    # PoseBusters' internal_energy check generates 50 conformers per
    # molecule: 94% of the geometry cost (161 vs 10 ms/mol) for one
    # boolean that the continuous strain energy already covers.
    geometry_energy_check: bool = False

    def hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def dump_params(params: Params, path: str | Path) -> Path:
    """Write `params` as YAML that `load_params` reads back unchanged.

    The UI builds Params from widget state and has to hand them to a
    worker process; this keeps the on-disk shape in one place next to the
    loader instead of spelling it out at the call site.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(asdict(params), sort_keys=False))
    return path


def load_params(path: str | Path) -> Params:
    with open(path) as f:
        raw = yaml.safe_load(f)
    inputs = tuple(
        Input(path=str(i["path"]), dataset=str(i["dataset"]), name=str(i["name"]))
        for i in raw["inputs"]
    )
    f = raw.get("filters", {})
    r = raw.get("reference") or None
    reference = Reference(
        path=str(r["path"]),
        dataset=str(r.get("dataset", "qm9")),
        tanimoto_threshold=float(r.get("tanimoto_threshold", 0.9)),
        max_molecules=(None if r.get("max_molecules", 20000) is None
                       else int(r.get("max_molecules", 20000))),
    ) if r else None
    return Params(
        filters=FilterFlags(
            valid=bool(f.get("valid", True)),
            unique=bool(f.get("unique", True)),
            even_electrons=bool(f.get("even_electrons", False)),
            novel=bool(f.get("novel", False)),
        ),
        inputs=inputs,
        output_dir=str(raw["output_dir"]),
        metrics_csv=str(raw["metrics_csv"]),
        artifacts_dir=str(raw["artifacts_dir"]),
        reference=reference,
        geometry=bool(raw.get("geometry", True)),
        geometry_energy_check=bool(raw.get("geometry_energy_check", False)),
    )
