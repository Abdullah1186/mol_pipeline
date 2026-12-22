"""WriteGeometry: persist ComputeGeometry's results.

Two artifacts, deliberately not the metrics CSV — `write_metrics.py`'s
columns are pinned by the baseline parity gate, so everything new lands
in its own file under the names in `catalog.py`.

  <name>_geometry.json  per-molecule PoseBusters pass/fail, planarity and
                        strain energy, plus the run-level summary with
                        pass rates and percentiles.
  <name>_bonds.csv      one row per bond: measured length, signed
                        deviation, and a z_score column left empty until
                        a reference run supplies per-key mean/stdev.

The dashboard reads the JSON the same way it reads *.ecomp.json.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .. import catalog
from ..context import RunContext
from .base import Step

BOND_COLUMNS = ("mol_index", "bond_key", "length_pm", "deviation_pm", "z_score")


class WriteGeometry(Step):
    name = "write_geometry"
    inputs = ("pb_results", "bond_rows", "planarity", "strain_energy",
              "geometry_summary")
    outputs = ("geometry_path", "bonds_path")

    def run(self, ctx: RunContext, *, pb_results, bond_rows, planarity,
            strain_energy, geometry_summary, **_: Any) -> dict[str, Any]:
        out_dir = Path(ctx.params.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        geometry_path = out_dir / catalog.geometry_json_name(ctx.input.name)
        payload = {
            "dataset": ctx.input.dataset,
            "source": ctx.input.name,
            "run_id": ctx.run_id,
            "summary": geometry_summary,
            # Index-aligned with the raw molecule set, like db_smiles.
            "per_molecule": {
                "posebusters": pb_results,
                "planarity_angstrom": planarity,
                "strain_energy_kcal_per_mol": strain_energy,
            },
        }
        _write_atomic(geometry_path, json.dumps(payload))

        bonds_path = out_dir / catalog.bonds_csv_name(ctx.input.name)
        tmp = bonds_path.with_name(bonds_path.name + ".tmp")
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=BOND_COLUMNS)
            writer.writeheader()
            writer.writerows(bond_rows)
        tmp.replace(bonds_path)

        return {"geometry_path": str(geometry_path), "bonds_path": str(bonds_path)}


def _write_atomic(path: Path, text: str) -> None:
    """Write-then-rename, so a reader never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)
