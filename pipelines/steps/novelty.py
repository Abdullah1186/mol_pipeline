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

Fidelity and coverage: the two directions of the same matrix
------------------------------------------------------------
The Tanimoto scan builds the full generated x reference similarity
matrix one row at a time. Two different numbers come out of it:

  fidelity  `max_ref_tanimoto` -- each generated molecule's nearest
            reference neighbour. The ROW maxima. High means "the
            reference already had something like this".
  coverage  `max_gen_tanimoto` -- each reference molecule's nearest
            generated neighbour. The COLUMN maxima. High means "the
            generated set reached this part of the space".

Coverage is free: it is an elementwise max over the row the scan has
already computed, so it costs one float array and one vectorised max
per molecule. No second scan and no extra similarity comparisons.

**Coverage is the more robust of the two axes.** Near-duplication rises
with `max_molecules` (2.9% at 5,000 reference molecules, 8.1% at
20,000) because each generated molecule takes a max over more
candidates, so the value can only increase as the reference grows.
Coverage does not behave that way: each reference molecule's
`max_gen_tanimoto` is a max over the *generated* set, which is fixed,
and `max_molecules` only decides which reference molecules get
evaluated. Since the sample is drawn with a fixed seed from the sorted
SMILES, coverage is an unbiased estimate of coverage against the full
reference set, while near-duplication is not comparable across sample
sizes at all.

Together they separate three failure modes a single novelty number
cannot tell apart: memorising a narrow slice (high near-duplication,
low coverage), exploring narrowly (low near-duplication, low coverage),
and exploring broadly (low near-duplication, high coverage).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import DataStructs

from ..context import RunContext
from ..reference import reference_fingerprints, reference_smiles
from .base import Step


class Novelty(Step):
    name = "novelty"
    inputs = ("db_smiles", "is_valid", "is_unique", "fingerprints")
    outputs = ("is_novel", "novelty", "novel_count",
               "max_ref_tanimoto", "near_dup_count", "near_dup_fraction",
               "max_gen_tanimoto", "coverage_count", "coverage_fraction")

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
                "max_gen_tanimoto": [],
                "coverage_count": 0,
                "coverage_fraction": 0.0,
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
        # `ref_list` is hoisted out of the loop: list(ref_fps.fps) inside it
        # copied a 20,000-element tuple once per generated molecule.
        ref_list = list(ref_fps.fps)
        n_ref = len(ref_list)
        max_ref_tanimoto: list[float | None] = [None] * n
        # Column maxima of the same matrix, accumulated as it is produced.
        max_gen_tanimoto = np.zeros(n_ref, dtype=float)
        near_dup_count = 0
        if ref_list:
            # Only the population the metric is defined over; the scan is
            # the expensive part and duplicates would add nothing.
            todo = [i for i in range(n)
                    if is_valid[i] and is_unique[i] and fingerprints[i] is not None]
            for k, i in enumerate(todo, start=1):
                sims = np.asarray(
                    DataStructs.BulkTanimotoSimilarity(fingerprints[i], ref_list))
                best = float(sims.max()) if sims.size else 0.0
                max_ref_tanimoto[i] = best
                if best >= ref.tanimoto_threshold:
                    near_dup_count += 1
                if sims.size:
                    np.maximum(max_gen_tanimoto, sims, out=max_gen_tanimoto)
                ctx.tick("novelty", k, len(todo))
        near_dup_fraction = near_dup_count / unique_count if unique_count else 0.0
        coverage_count = int((max_gen_tanimoto >= ref.tanimoto_threshold).sum())
        coverage_fraction = coverage_count / n_ref if n_ref else 0.0

        print(f"Novelty over {unique_count} unique molecules: {novelty * 100:.2f}%"
              f"  (reference: {len(ref_smiles)} molecules)")
        if ref_list:
            note = (f", sampled {ref_fps.n_used} of {ref_fps.n_total}"
                    if ref_fps.subsampled else "")
            print(f"Near-duplicates at Tanimoto >= {ref.tanimoto_threshold}: "
                  f"{near_dup_count} ({near_dup_fraction * 100:.2f}%){note}")
            print(f"Coverage at Tanimoto >= {ref.tanimoto_threshold}: "
                  f"{coverage_count} of {n_ref} reference molecules "
                  f"({coverage_fraction * 100:.2f}%)")

        return {
            "is_novel": is_novel,
            "novelty": novelty,
            "novel_count": novel_count,
            "max_ref_tanimoto": max_ref_tanimoto,
            "near_dup_count": near_dup_count,
            "near_dup_fraction": near_dup_fraction,
            "max_gen_tanimoto": [float(v) for v in max_gen_tanimoto],
            "coverage_count": coverage_count,
            "coverage_fraction": coverage_fraction,
        }
