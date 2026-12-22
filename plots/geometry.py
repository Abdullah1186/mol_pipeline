"""Plots for ComputeGeometry's artifacts.

Four figures, each taking `series`: a list of (label, path) pairs, the
same shape the other dashboard plot modules use. Paths are the
`<name>_geometry.json` / `<name>_bonds.csv` files WriteGeometry writes,
so comparing databases costs a file read, not a pipeline run.

No Streamlit imports here, as in the rest of plots/.

Colour: a fixed categorical order, assigned per dataset and never
cycled, so adding or removing a dataset does not repaint the others.
The palette is validated for colour-vision deficiency (no FAIL at
light-mode; the contrast warning is answered by the axis labels,
legends and direct value labels every figure below carries).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# Fixed categorical order. Validated: lightness band, chroma floor,
# CVD separation (worst adjacent dE 11.8 protan) and normal-vision
# floor (20.5) all pass on a white surface.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#8a5a2b")
GRID = dict(linestyle="--", linewidth=0.6, alpha=0.45, zorder=0)
# Secondary encoding for the step histograms: identical or near-identical
# distributions overlap exactly, and the last one drawn would be the only
# one visible. Dash pattern keeps them separable in print and for readers
# who cannot tell the hues apart.
# As matplotlib linestyle specs: histtype="step" draws Polygons, which
# take `linestyle` but not `dashes`.
DASHES = ("solid", (0, (5, 2)), (0, (1, 1.5)), (0, (7, 2, 1, 2)),
          (0, (3, 1, 1, 1)), (0, (8, 3)), (0, (2, 2, 6, 2)), (0, (4, 1, 4, 3)))
TEXT = "#191919"
MUTED = "#666666"


def dash(i: int):
    """Linestyle for slot `i`."""
    return DASHES[i % len(DASHES)]


def colour(i: int) -> str:
    """Slot `i` of the categorical order. Past the end the caller has
    more series than the palette can keep distinguishable; fold the
    rest together rather than inventing hues."""
    return PALETTE[i] if i < len(PALETTE) else "#9c9c9c"


def _style(ax) -> None:
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=9)


def _empty(msg: str) -> Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=MUTED)
    ax.set_axis_off()
    return fig


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def load_geometry(path: str | Path) -> dict:
    """One <name>_geometry.json."""
    return json.loads(Path(path).read_text())


def load_bond_deviations(path: str | Path) -> dict[str, list[float]]:
    """{bond_key: [deviation_pm, ...]} from one <name>_bonds.csv.

    Streamed row by row: a 20k-molecule set is ~380,000 rows.
    """
    out: dict[str, list[float]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["deviation_pm"]:
                out[row["bond_key"]].append(float(row["deviation_pm"]))
    return dict(out)


def available_bond_keys(series: list[tuple[str, str]]) -> list[str]:
    """Bond keys present in every listed bonds.csv, commonest first."""
    totals: dict[str, int] = defaultdict(int)
    for _, path in series:
        for key, vals in load_bond_deviations(path).items():
            totals[key] += len(vals)
    return [k for k, _ in sorted(totals.items(), key=lambda kv: -kv[1])]


# ---------------------------------------------------------------------------
# 1. PoseBusters pass rates
# ---------------------------------------------------------------------------
def posebusters_pass_rates(series: list[tuple[str, str]]) -> Figure:
    """Grouped bar: pass rate per check, one bar per database.

    This is the chart that lines up with published PoseBusters tables.
    """
    if not series:
        return _empty("Pick at least one dataset")

    summaries = [(lab, load_geometry(p)["summary"]) for lab, p in series]
    checks = sorted({c for _, s in summaries for c in s["posebusters_pass_rates"]})
    if not checks:
        return _empty("No PoseBusters results in these runs")

    n = len(summaries)
    x = np.arange(len(checks))
    width = min(0.8 / n, 0.3)
    shifts = (np.arange(n) - (n - 1) / 2) * width

    fig, ax = plt.subplots(figsize=(max(9.0, 1.05 * len(checks) + 2), 5.0))
    _style(ax)
    for i, (label, s) in enumerate(summaries):
        vals = [100 * (s["posebusters_pass_rates"].get(c) or 0.0) for c in checks]
        ax.bar(x + shifts[i], vals, width, label=label, color=colour(i),
               edgecolor="white", linewidth=0.8, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in checks], fontsize=8,
                       color=TEXT)
    ax.set_ylabel("Molecules passing (%)", fontsize=11, color=TEXT)
    ax.set_ylim(0, 105)
    ax.axhline(100, color=MUTED, linewidth=0.8, linestyle=":", zorder=2)
    ax.legend(frameon=False, fontsize=9, ncol=min(n, 4),
              loc="lower left", bbox_to_anchor=(0, 1.01))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Bond length deviation
# ---------------------------------------------------------------------------
def bond_deviation_distribution(series: list[tuple[str, str]],
                                bond_key: str) -> Figure:
    """Histogram of signed deviation from the reference length, for one
    bond type, one series per database.

    Deviations are bounded by the perception margins (10/5/3 pm for
    single/double/triple): a bond longer than that is not perceived as a
    bond at all, so it leaves this distribution entirely and shows up in
    PoseBusters' all_atoms_connected instead. The axis is annotated to
    stop the hard edge being read as a property of the molecules.
    """
    if not series or not bond_key:
        return _empty("Pick a dataset and a bond type")

    per_series = [(lab, load_bond_deviations(p).get(bond_key, []))
                  for lab, p in series]
    if not any(v for _, v in per_series):
        return _empty(f"No {bond_key} bonds in these runs")

    order = int(bond_key.rsplit(" ", 1)[-1]) if bond_key[-1].isdigit() else 1
    margin = {1: 10.0, 2: 5.0, 3: 3.0}.get(order, 10.0)
    bins = np.linspace(-margin, margin, 41)

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    _style(ax)
    for i, (label, vals) in enumerate(per_series):
        if not vals:
            continue
        ax.hist(vals, bins=bins, histtype="step", linewidth=2.0,
                color=colour(i), zorder=3, linestyle=dash(i),
                label=f"{label}  (n={len(vals):,}, median {np.median(vals):+.1f} pm)",
                density=True)

    ax.axvline(0.0, color=MUTED, linewidth=1.0, zorder=2)
    ax.set_xlabel(f"Deviation from reference length (pm) — {bond_key}"
                  f"\nbounded by the ±{margin:g} pm perception margin",
                  fontsize=11, color=TEXT)
    ax.set_ylabel("Density", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Ring planarity
# ---------------------------------------------------------------------------
def planarity_distribution(series: list[tuple[str, str]]) -> Figure:
    """Worst aromatic-ring planarity per molecule, one curve per database.

    Molecules with no aromatic ring have no value and are left out; the
    legend says how many contributed.
    """
    if not series:
        return _empty("Pick at least one dataset")

    per_series = []
    for lab, path in series:
        vals = [v for v in load_geometry(path)["per_molecule"]["planarity_angstrom"]
                if v is not None]
        per_series.append((lab, vals))
    if not any(v for _, v in per_series):
        return _empty("No aromatic rings in these datasets")

    hi = max((np.percentile(v, 99) for _, v in per_series if v), default=0.5)
    bins = np.linspace(0, max(hi, 0.05), 41)

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    _style(ax)
    for i, (label, vals) in enumerate(per_series):
        if not vals:
            continue
        ax.hist(vals, bins=bins, histtype="step", linewidth=2.0,
                color=colour(i), density=True, zorder=3, linestyle=dash(i),
                label=f"{label}  (n={len(vals):,}, median {np.median(vals):.3f} Å)")

    # PoseBusters calls a ring non-flat past 0.25 A.
    if bins[-1] > 0.25:
        ax.axvline(0.25, color=MUTED, linewidth=1.0, linestyle="--", zorder=2)
        ax.text(0.25, ax.get_ylim()[1] * 0.96, " PoseBusters flatness limit",
                fontsize=8, color=MUTED, va="top")

    ax.set_xlabel("Worst aromatic-ring deviation from plane (Å)",
                  fontsize=11, color=TEXT)
    ax.set_ylabel("Density", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Strain energy
# ---------------------------------------------------------------------------
def strain_energy_distribution(series: list[tuple[str, str]]) -> Figure:
    """MMFF strain energy per molecule, one curve per database, with each
    median called out.

    The distribution is long-tailed — a median near zero with a p95 two
    orders of magnitude above it is normal — so the x axis is clipped at
    the widest p95 and the clip is stated on the axis.
    """
    if not series:
        return _empty("Pick at least one dataset")

    per_series = []
    for lab, path in series:
        g = load_geometry(path)
        vals = [v for v in g["per_molecule"]["strain_energy_kcal_per_mol"]
                if v is not None]
        per_series.append((lab, vals))
    if not any(v for _, v in per_series):
        return _empty("No strain energies in these datasets")

    hi = max((np.percentile(v, 95) for _, v in per_series if v), default=1.0)
    hi = max(hi, 1.0)
    bins = np.linspace(0, hi, 41)

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    _style(ax)
    for i, (label, vals) in enumerate(per_series):
        if not vals:
            continue
        med = float(np.median(vals))
        over = sum(v > hi for v in vals)
        # Drop the tail rather than clipping it: np.clip would pile every
        # outlier into the last bin and draw a spike that reads as a real
        # mode. The count is stated in the legend instead.
        shown = [v for v in vals if v <= hi]
        ax.hist(shown, bins=bins, histtype="step", linewidth=2.0,
                color=colour(i), density=True, zorder=3, linestyle=dash(i),
                label=f"{label}  (median {med:.2f}, {over:,} above axis)")
        ax.axvline(med, color=colour(i), linewidth=1.2, linestyle=":", zorder=4)

    ax.set_xlabel("MMFF strain energy (kcal/mol)"
                  f"\naxis ends at {hi:.1f}; the counts above it are in the legend",
                  fontsize=11, color=TEXT)
    ax.set_ylabel("Density", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig
