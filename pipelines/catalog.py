"""Output filename rules."""

from __future__ import annotations

from .config import FilterFlags


def geometry_json_name(name: str) -> str:
    """Per-molecule geometry results + the run-level summary."""
    return f"{name}_geometry.json"


def bonds_csv_name(name: str) -> str:
    """One row per bond. CSV, not JSON: a 20k-molecule set is ~380,000
    rows, where JSON's repeated keys roughly double the file for no
    gain — NEW_METRICS.md allows either."""
    return f"{name}_bonds.csv"


def novelty_json_name(name: str) -> str:
    """Per-molecule nearest-neighbour similarities + the run-level summary."""
    return f"{name}_novelty.json"


def filtered_db_name(name: str, *, filters: FilterFlags) -> str:
    """Filename for the filtered output DB.

    Suffix encodes which filters were applied so different runs don't
    overwrite each other:
      valid+unique               -> _filtered_VU.db
      valid+unique+even_e        -> _filtered_VUE.db
      valid+unique+novel         -> _filtered_VUN.db
      etc. ('none' -> _filtered_raw.db)

    The letters are V/U/E/N in that fixed order. `VUN` here is a
    filename suffix and has nothing to do with the CSV's
    `Odd_e_before_filtering_VUN` / `Odd_e_after_filtering_VUN` columns,
    where the same three letters are inherited from the old filter.py
    and mean the valid/unique/novel-kept set regardless of which filters
    actually ran. Checked against baselines/: those files are named
    `*_filtered.db` and `*_filtered_odd_e.db`, so no new suffix collides
    with one, and the parity gate diffs the CSV only.
    """
    parts = []
    if filters.valid: parts.append("V")
    if filters.unique: parts.append("U")
    if filters.even_electrons: parts.append("E")
    if filters.novel: parts.append("N")
    suffix = "".join(parts) if parts else "raw"
    return f"{name}_filtered_{suffix}.db"
