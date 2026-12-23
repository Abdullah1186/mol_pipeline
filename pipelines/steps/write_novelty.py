"""WriteNovelty: persist the Tanimoto scan Novelty would otherwise discard.

`Novelty` computes a full generated x reference similarity matrix and
reduces it to two vectors of maxima. Those are the expensive part of the
run and nothing downstream reads them, so without this step they are
thrown away when the runner's bag goes out of scope.

Not the metrics CSV: `write_metrics.COLUMNS` is pinned by the baseline
parity gate, so the new numbers land in their own file under the name in
`catalog.py`, exactly as the geometry artifacts do.

  <name>_novelty.json   per-molecule nearest-neighbour similarities in
                        both directions, plus the run-level summary.

Why the summary carries the reference metadata
----------------------------------------------
`near_dup_fraction` and `coverage_fraction` are both uninterpretable
without the threshold they were cut at and the size of the reference
sample, and the two move in different ways: near-duplication rises with
`n_used`, coverage does not (see `novelty.py`'s docstring). Recording
threshold, n_total, n_used, subsampled and seed is therefore mandatory,
not decoration -- two runs' headline fractions can only be compared when
those agree.

Those five come off `ReferenceFingerprints`, which is read back here
rather than threaded through the bag. `reference_fingerprints` is
`lru_cache`d on the same key `Novelty` used moments earlier, so this is
a dict lookup, not a second load -- and deliberately not a second cache
layer in front of it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import catalog
from ..context import RunContext
from ..reference import reference_fingerprints
from .base import Step
from .compute_geometry import summarise


class WriteNovelty(Step):
    name = "write_novelty"
    inputs = ("max_ref_tanimoto", "max_gen_tanimoto", "is_valid",
              "is_unique", "is_novel", "near_dup_count",
              "near_dup_fraction", "coverage_count", "coverage_fraction")
    outputs = ("novelty_path",)

    def run(self, ctx: RunContext, *, max_ref_tanimoto, max_gen_tanimoto,
            is_valid, is_unique, is_novel, near_dup_count, near_dup_fraction,
            coverage_count, coverage_fraction, **_: Any) -> dict[str, Any]:
        out_dir = Path(ctx.params.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / catalog.novelty_json_name(ctx.input.name)

        ref = ctx.params.reference
        ref_meta: dict | None = None
        threshold: float | None = None
        if ref is not None:
            threshold = ref.tanimoto_threshold
            fps = reference_fingerprints(ref.path, ref.dataset, ref.max_molecules)
            ref_meta = {
                "path": ref.path,
                "dataset": ref.dataset,
                "n_total": fps.n_total,
                "n_used": fps.n_used,
                "subsampled": fps.subsampled,
                "seed": fps.seed,
            }

        payload = {
            "dataset": ctx.input.dataset,
            "source": ctx.input.name,
            "run_id": ctx.run_id,
            # Index-aligned with the raw molecule set, like db_smiles.
            "fidelity": {"max_ref_tanimoto": list(max_ref_tanimoto)},
            # Index-aligned with the reference sample, NOT with the above.
            "coverage": {"max_gen_tanimoto": list(max_gen_tanimoto)},
            "summary": {
                "tanimoto_threshold": threshold,
                "valid_count": int(sum(is_valid)),
                "unique_count": int(sum(is_unique)),
                "novel_count": int(sum(is_novel)),
                "near_dup_count": near_dup_count,
                "near_dup_fraction": near_dup_fraction,
                "coverage_count": coverage_count,
                "coverage_fraction": coverage_fraction,
                "reference": ref_meta,
                # Same mean + p5/p25/p50/p75/p95 convention as geometry,
                # and for the same reason: a mean hides a bimodal
                # distribution, which is exactly the shape that matters
                # here (a memorising model is a spike near 1.0 plus a
                # broad low hump, whose mean looks unremarkable).
                "fidelity_percentiles": summarise(max_ref_tanimoto),
                "coverage_percentiles": summarise(max_gen_tanimoto),
            },
        }
        _write_atomic(path, json.dumps(payload))
        return {"novelty_path": str(path)}


def _write_atomic(path: Path, text: str) -> None:
    """Write-then-rename, so a reader never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)
