"""Runner: build the step list and execute it per input.

What the runner does per input:
  1. load_db                              -> molecules, source_ids
  2. scan_odd_e_before(molecules)         -> odd_before
  3. evaluate(molecules, source_ids)      -> V/U + is_valid + is_unique
  3b. fingerprint(db_smiles)              -> fingerprints (ECFP4)
  3c. novelty(...)                        -> is_novel, novelty, fidelity +
                                             coverage Tanimoto vectors
      write_novelty(...)                  -> <name>_novelty.json
  3d. write_jsons("raw")                  -> <name>_raw.{smiles,ecomp}.json
  3e. compute_geometry(molecules)         -> posebusters + bonds + strain
      write_geometry(...)                 -> <name>_{geometry.json,bonds.csv}
                                             (both skipped unless params.geometry)
  4. apply_filters(...)                   -> kept_molecules, kept_source_ids
  5. scan_odd_e_after(kept_molecules)     -> odd_after (in final kept set)
  6. write_db(kept_source_ids)            -> output_path
     write_jsons(filtered)                -> <name>_filtered_*.{smiles,ecomp}.json
  7. write_metrics(...)                   -> csv_path

Neither geometry nor the near-duplicate/coverage numbers reach the
metrics CSV: its columns are pinned by the baseline parity gate, so the
new measurements go to their own files. The CSV's `Novel`/`Novelty`
columns already exist and do carry real values once a reference is
configured -- which changes them from 0 and so breaks parity against
baselines/ by design.

Artifacts flow by *name*: each step declares its `inputs` tuple, the
runner pulls those names out of the per-pair `bag` dict.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Params, load_params
from .context import RunContext
from .manifest import Manifest, new_run_id
from .steps.apply_filters import ApplyFilters
from .steps.evaluate import Evaluate
from .steps.fingerprint import Fingerprint
from .steps.compute_geometry import ComputeGeometry
from .steps.load_db import LoadDB
from .steps.novelty import Novelty
from .steps.scan_odd_e import ScanOddE
from .steps.write_db import WriteDB
from .steps.write_geometry import WriteGeometry
from .steps.write_jsons import WriteJSONs
from .steps.write_novelty import WriteNovelty
from .steps.write_metrics import WriteMetrics, write_header
from . import catalog


def _run_pair(ctx: RunContext) -> None:
    print(f"[{ctx.input.name}] starting")
    bag: dict = {}

    # 1. load
    bag.update(LoadDB().execute(ctx))
    total = len(bag["molecules"])

    # 2. odd-e scan on raw
    odd_before = ScanOddE("before").execute(ctx, molecules=bag["molecules"])["odd_count"]

    # 3. V/U/N measurement + per-mol flags + cached SMILES
    bag.update(Evaluate().execute(
        ctx, molecules=bag["molecules"], source_ids=bag["source_ids"]
    ))

    # 3b. ECFP4 per molecule, consumed by Novelty's near-duplicate scan
    bag.update(Fingerprint().execute(ctx, db_smiles=bag["db_smiles"]))

    # 3c. novelty against the configured reference set (all-zero without one)
    bag.update(Novelty().execute(
        ctx,
        db_smiles=bag["db_smiles"], is_valid=bag["is_valid"],
        is_unique=bag["is_unique"], fingerprints=bag["fingerprints"],
    ))

    # The Tanimoto scan is the expensive half of novelty and nothing
    # downstream reads its output, so persist it before the bag is gone.
    WriteNovelty().execute(
        ctx,
        max_ref_tanimoto=bag["max_ref_tanimoto"],
        max_gen_tanimoto=bag["max_gen_tanimoto"],
        is_valid=bag["is_valid"], is_unique=bag["is_unique"],
        is_novel=bag["is_novel"],
        near_dup_count=bag["near_dup_count"],
        near_dup_fraction=bag["near_dup_fraction"],
        coverage_count=bag["coverage_count"],
        coverage_fraction=bag["coverage_fraction"],
    )

    # 3d. smiles + ecomp JSONs for the raw molecule set — reuses the SMILES
    # computed in Evaluate so no second RDKit pass.
    WriteJSONs("raw", basename=f"{ctx.input.name}_raw").execute(
        ctx, molecules=bag["molecules"], smiles=bag["db_smiles"],
    )

    # 3e. geometry: the slow step, so it is opt-out via params.geometry.
    # Results go to their own artifacts — the metrics CSV is pinned by
    # the baseline parity gate and must not gain columns.
    if ctx.params.geometry:
        geom = ComputeGeometry().execute(ctx, molecules=bag["molecules"])
        WriteGeometry().execute(ctx, **geom)

    # 4. apply user-selected filter criteria
    bag.update(ApplyFilters().execute(
        ctx,
        molecules=bag["molecules"], source_ids=bag["source_ids"],
        is_valid=bag["is_valid"], is_unique=bag["is_unique"],
        is_novel=bag["is_novel"],
    ))

    # 5. odd-e scan on the FINAL kept set (post-filter)
    odd_after = ScanOddE("after").execute(
        ctx, molecules=bag["kept_molecules"]
    )["odd_count"]

    # 6. write filtered DB + filtered JSONs (basename matches the .db stem
    # so the three files sit side by side: <name>_filtered_VU.{db,smiles.json,ecomp.json})
    WriteDB().execute(
        ctx, kept_source_ids=bag["kept_source_ids"], n_source_rows=total,
    )
    filtered_basename = Path(
        catalog.filtered_db_name(ctx.input.name, filters=ctx.params.filters)
    ).stem
    # Reuse cached SMILES, indexed by the kept positions in the original list.
    kept_smiles = [bag["db_smiles"][i] for i in bag["kept_indices"]]
    WriteJSONs("filtered", basename=filtered_basename).execute(
        ctx, molecules=bag["kept_molecules"], smiles=kept_smiles,
    )

    # 7. append CSV row
    WriteMetrics().execute(
        ctx,
        total=total,
        odd_before=odd_before,
        valid_count=bag["valid_count"],
        validity=bag["validity"],
        unique_count=bag["unique_count"],
        uniqueness=bag["uniqueness"],
        novel_count=bag["novel_count"],
        novelty=bag["novelty"],
        odd_after=odd_after,
        final_kept=len(bag["kept_molecules"]),
        filters_applied=ctx.params.filters.applied_label(),
    )
    print(f"[{ctx.input.name}] done — kept {len(bag['kept_molecules'])} / {total}")


def run(params: Params, on_progress=None) -> Manifest:
    """Execute the pipeline against an in-memory Params. Returns the
    Manifest so callers (CLI, Streamlit UI, tests) can inspect lineage.

    on_progress: optional callable(file_idx, n_files, name, stage, done, total)
    called as each input's long steps (load_db, evaluate, write_db) work
    through molecules. Lets the UI drive a progress bar with an ETA."""
    run_id = new_run_id()
    manifest = Manifest(
        run_id=run_id,
        params_hash=params.hash(),
        artifacts_dir=Path(params.artifacts_dir),
    )
    print(f"run_id={run_id}  params_hash={params.hash()}  n_inputs={len(params.inputs)}")

    # Make sure output_dir + metrics_csv parent exist before any step runs.
    Path(params.output_dir).mkdir(parents=True, exist_ok=True)
    Path(params.metrics_csv).parent.mkdir(parents=True, exist_ok=True)

    # CSV header written once per run (matches old filter.py:18-25 — 'w' mode wipes existing)
    write_header(params.metrics_csv)

    total = len(params.inputs)
    for i, inp in enumerate(params.inputs):
        progress = None
        if on_progress is not None:
            def progress(stage, done, n, _i=i, _name=inp.name):
                on_progress(_i, total, _name, stage, done, n)
        ctx = RunContext(
            run_id=run_id, params=params, manifest=manifest, input=inp,
            progress=progress,
        )
        _run_pair(ctx)

    print(f"manifest: {manifest.path}")
    print(f"metrics:  {params.metrics_csv}")
    return manifest


def main(params_path: str = "pipelines/params.yaml") -> None:
    """CLI entry: load YAML, run."""
    run(load_params(params_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="pipelines/params.yaml")
    args = parser.parse_args()
    main(args.params)
