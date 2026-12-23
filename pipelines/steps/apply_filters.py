"""ApplyFilters: AND together user-selected criteria into one mask.

Inputs: molecules + source_ids + per-mol bool masks from Evaluate.
Output: kept_molecules + kept_source_ids.

Each criterion is governed by a flag on ctx.params.filters. Criteria
not selected are treated as "all True" (i.e. don't constrain).
"""

from __future__ import annotations

from typing import Any

from ..context import RunContext
from ..datasets import has_odd_electrons, info_for
from .base import Step


class ApplyFilters(Step):
    name = "apply_filters"
    inputs = ("molecules", "source_ids", "is_valid", "is_unique", "is_novel")
    outputs = ("kept_molecules", "kept_source_ids", "kept_indices")

    def run(
        self, ctx: RunContext, *, molecules, source_ids, is_valid, is_unique,
        is_novel, **_: Any
    ) -> dict[str, Any]:
        flags = ctx.params.filters
        info = info_for(ctx.input.dataset)
        n = len(molecules)

        keep_valid = is_valid if flags.valid else [True] * n
        keep_unique = is_unique if flags.unique else [True] * n
        keep_even = (
            [not has_odd_electrons(at, info) for _, at in molecules]
            if flags.even_electrons else [True] * n
        )
        # is_novel is all-False when no reference is configured, which is
        # why the flag defaults off and the UI disables it until one is
        # set -- see FilterFlags' docstring.
        keep_novel = is_novel if flags.novel else [True] * n

        mask = [v and u and e and nv for v, u, e, nv
                in zip(keep_valid, keep_unique, keep_even, keep_novel)]
        kept_indices = [i for i, k in enumerate(mask) if k]
        kept_mols = [molecules[i] for i in kept_indices]
        kept_ids = [source_ids[i] for i in kept_indices]
        return {
            "kept_molecules": kept_mols,
            "kept_source_ids": kept_ids,
            "kept_indices": kept_indices,
        }
