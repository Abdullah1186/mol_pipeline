"""Novelty: how much of a generated set the reference set already had.

Two measures of the same idea, and the gap between them is the point.

Strict novelty is an exact canonical-SMILES match. A molecule one methyl
group away from a reference molecule is a different string, so strict
novelty calls it novel. Its ECFP barely moves, so the Tanimoto measure
calls it a near-duplicate. A model that memorises scaffolds and
decorates them scores high on the first and low on the second.

Population and denominator
--------------------------
Both measures are computed over **unique valid** molecules, and
`novelty = novel_count / unique_count`, matching the existing
`uniqueness = unique_count / valid_count` and what MOSES and GuacaMol
report. The convention varies between papers and the number means
nothing without it.

NEW_METRICS.md spells the mask as `is_novel[i] = is_valid[i] and
db_smiles[i] not in reference_set` while also dividing by
`unique_count`. Those two together can exceed 1.0 — 100 valid molecules
that are 10 distinct structures, all novel, would give 100/10 = 10.0.
`is_unique` is therefore part of the mask here, so `sum(is_novel) ==
novel_count` and the ratio stays in [0, 1].

With no reference configured every field is zero/None, so the metrics
CSV comes out exactly as it does today and the parity gate still passes.

Cost, and why the near-duplicate rate is not a free-standing number
-------------------------------------------------------------------
EDM_qm9 (18,004 unique) against QM9 (127,722 unique), 10-core Mac:

    reference .db parsed          23.7 s   (once per run, cached;
                                            a *.smiles.json is instant)
    Tanimoto vs 5,000 sampled      4 s     near-duplicates  2.9%
    Tanimoto vs 20,000 sampled    16 s     near-duplicates  8.1%

The rate nearly triples with a larger sample, because a bigger reference
is a bigger chance of a close match. Near-duplicate rates are therefore
only comparable between runs that used the same `max_molecules`, which
is why `n_used`/`subsampled` are recorded alongside them. `novelty`
itself is exact: strict matching uses the whole reference set.
"""

from __future__ import annotations

from typing import Any

from rdkit import DataStructs

from ..context import RunContext
from ..reference import reference_fingerprints, reference_smiles
from .base import Step


class Novelty(Step):
    name = "novelty"
    inputs = ("db_smiles", "is_valid", "is_unique", "fingerprints")
    outputs = ("is_novel", "novelty", "novel_count",
               "max_ref_tanimoto", "near_dup_count", "near_dup_fraction")

    def run(self, ctx: RunContext, *, db_smiles, is_valid, is_unique,
            fingerprints, **_: Any) -> dict[str, Any]:
        n = len(db_smiles)
        ref = ctx.params.reference
        if ref is None:
            return {
                "is_novel": [False] * n,
                "novelty": 0.0,
                "novel_count": 0,
                "max_ref_tanimoto": [None] * n,
                "near_dup_count": 0,
                "near_dup_fraction": 0.0,
            }

        unique_count = sum(is_unique)

        # --- strict: exact canonical SMILES match -----------------------
        ref_smiles = reference_smiles(ref.path, ref.dataset)
        is_novel = [
            bool(v and u and smi not in ref_smiles)
            for v, u, smi in zip(is_valid, is_unique, db_smiles)
        ]
        novel_count = sum(is_novel)
        novelty = novel_count / unique_count if unique_count else 0.0

        # --- near-duplicate: max Tanimoto to the reference --------------
        ref_fps = reference_fingerprints(
            ref.path, ref.dataset, ref.max_molecules)
        max_ref_tanimoto: list[float | None] = [None] * n
        near_dup_count = 0
        if ref_fps.fps:
            # Only the population the metric is defined over; the scan is
            # the expensive part and duplicates would add nothing.
            todo = [i for i in range(n)
                    if is_valid[i] and is_unique[i] and fingerprints[i] is not None]
            for k, i in enumerate(todo, start=1):
                sims = DataStructs.BulkTanimotoSimilarity(
                    fingerprints[i], list(ref_fps.fps))
                best = max(sims) if sims else 0.0
                max_ref_tanimoto[i] = best
                if best >= ref.tanimoto_threshold:
                    near_dup_count += 1
                ctx.tick("novelty", k, len(todo))
        near_dup_fraction = near_dup_count / unique_count if unique_count else 0.0

        print(f"Novelty over {unique_count} unique molecules: {novelty * 100:.2f}%"
              f"  (reference: {len(ref_smiles)} molecules)")
        if ref_fps.fps:
            note = (f", sampled {ref_fps.n_used} of {ref_fps.n_total}"
                    if ref_fps.subsampled else "")
            print(f"Near-duplicates at Tanimoto >= {ref.tanimoto_threshold}: "
                  f"{near_dup_count} ({near_dup_fraction * 100:.2f}%){note}")

        return {
            "is_novel": is_novel,
            "novelty": novelty,
            "novel_count": novel_count,
            "max_ref_tanimoto": max_ref_tanimoto,
            "near_dup_count": near_dup_count,
            "near_dup_fraction": near_dup_fraction,
        }
