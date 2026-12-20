"""WriteDB: write kept molecules to a new ASE .db file.

Reads the source DB by path to fetch original Atoms objects (preserves
any metadata our (positions, atom_types) tuple discarded).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ase.db import connect

from .. import catalog
from ..context import RunContext
from .base import Step


class WriteDB(Step):
    name = "write_db"
    inputs = ("kept_source_ids",)
    outputs = ("output_path",)

    def run(
        self, ctx: RunContext, *, kept_source_ids,
        n_source_rows: int | None = None, **_: Any,
    ) -> dict[str, Any]:
        """n_source_rows: optional row count of the source DB (LoadDB already
        knows it), used only for progress reporting; counted here if absent."""
        if not kept_source_ids:
            return {"output_path": None}

        out_name = catalog.filtered_db_name(
            ctx.input.name, filters=ctx.params.filters
        )
        out_path = Path(ctx.params.output_dir) / out_name

        src = connect(ctx.input.path)
        # Output is private to this run, so skip the per-write lock file.
        dst = connect(str(out_path), use_lock_file=False)
        # One sequential scan of the source instead of src.get(sid) per row
        # (each get() opens a fresh SQLite connection). select() yields rows
        # in id order, the same order LoadDB produced kept_source_ids in.
        # `with src, dst:` holds one connection on each side for the whole
        # loop (ASE otherwise reconnects per row) and commits dst once.
        kept = set(kept_source_ids)
        with src, dst:
            total = n_source_rows if n_source_rows is not None else src.count()
            for n, row in enumerate(src.select(), start=1):
                if row.id in kept:
                    dst.write(row.toatoms())
                ctx.tick("write_db", n, total)

        return {"output_path": str(out_path)}
