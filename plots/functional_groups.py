"""Functional-group and ring/IHD plots, driven by smiles.json files.

Ports of the plots in functional_groups.py, cleaned up for Streamlit:
  - take explicit (label, payload) pairs instead of base_dir + arg tuples
  - return a matplotlib Figure (no plt.show() / input())
  - split into compute (cacheable, RDKit-heavy) and plot (cheap) halves

Plots:
  instances_barplot  — port of create_barplot_all: for each dataset, the
                       proportion of valid molecules containing the SMARTS
                       pattern exactly k times (k = 1, 2, ...).
  ring_types_plot    — port of the combined ring types/counts plot in
                       plot_misc_data: share of molecules with no rings, or
                       with 1 / 2 / 3 / 4+ aromatic, unsaturated aliphatic
                       and saturated rings.
  ihd_barplot        — port of the (commented-out) average IHD barplot.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from rdkit import Chem, RDLogger
from rdkit.Chem import Lipinski

RDLogger.DisableLog("rdApp.*")

# Common groups offered in the dashboard; any SMARTS can also be typed in.
PRESET_GROUPS: dict[str, str] = {
    "Hydroxyl (alcohol/phenol)": "[OX2H][#6]",
    "Carbonyl": "[CX3]=[OX1]",
    "Carboxylic acid": "[CX3](=O)[OX2H1]",
    "Ester": "[#6][CX3](=O)[OX2H0][#6]",
    "Ether": "[OD2]([#6])[#6]",
    "Amine": "[NX3;H2,H1,H0;!$(NC=O)]",
    "Amide": "[NX3][CX3](=[OX1])",
    "Nitrile": "[NX1]#[CX2]",
    "Halogen": "[F,Cl,Br,I]",
    "Thiol": "[#16X2H]",
    "Aromatic ring (6)": "a1aaaaa1",
}

RING_TYPES = ("aromatic", "unsaturated aliphatic", "saturated")
_COUNT_KEYS = ("1", "2", "3", "4+")


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
def load_mols(smiles_path: str | Path) -> list[Chem.Mol]:
    """Parse every SMILES in the file, dropping invalid ones (None, '',
    'INVALID', or anything RDKit can't parse)."""
    smiles = json.loads(Path(smiles_path).read_text())
    mols = []
    for s in smiles:
        if not s or s == "INVALID":
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mols.append(m)
    return mols


def instance_counts(mols: list[Chem.Mol], smarts: str) -> dict:
    """Matches of `smarts` per molecule.

    Returns {"n_valid": int, "per_count": {k: n_molecules_with_k_matches}}
    for k >= 1 (molecules with no match are left out, as in
    get_instances). Raises ValueError for an unparseable SMARTS.
    """
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        raise ValueError(f"Invalid SMARTS: {smarts!r}")
    counts = Counter()
    for m in mols:
        k = len(m.GetSubstructMatches(patt))
        if k:
            counts[k] += 1
    return {"n_valid": len(mols), "per_count": dict(counts)}


def misc_stats(mols: list[Chem.Mol]) -> dict:
    """Ring-type counts and IHD per molecule (port of get_misc_info)."""
    n_rings: list[int] = []
    by_type: dict[str, list[int]] = {t: [] for t in RING_TYPES}
    ihd: list[float] = []
    for m in mols:
        n_rings.append(m.GetRingInfo().NumRings())
        aro = Lipinski.NumAromaticRings(m)
        ali = Lipinski.NumAliphaticRings(m)
        sat = Lipinski.NumSaturatedRings(m)
        by_type["aromatic"].append(aro)
        by_type["unsaturated aliphatic"].append(ali - sat)
        by_type["saturated"].append(sat)

        sym = [a.GetSymbol() for a in m.GetAtoms()]
        c = sym.count("C")
        n = sym.count("N")
        x = sum(s in ("F", "Cl", "Br", "I") for s in sym)
        h = sum(a.GetTotalNumHs() for a in m.GetAtoms())
        ihd.append((2 * c + 2 - h + n - x) / 2)
    return {"n_rings": n_rings, "by_type": by_type, "ihd": ihd}


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _empty(msg: str) -> Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.text(0.5, 0.5, msg, ha="center", va="center")
    ax.set_axis_off()
    return fig


def _style(ax) -> None:
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _pad_x(ax, n: int) -> None:
    """Keep bars a sensible width when there are only 1-2 datasets."""
    pad = max(0.0, (3 - n) / 2)
    ax.set_xlim(-0.5 - pad, n - 0.5 + pad)


def _cycle() -> list[str]:
    return plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#4C72B0"])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def instances_barplot(series: list[tuple[str, dict]], group_name: str) -> Figure:
    """Grouped bars: proportion of valid molecules with the group k times.

    series: list of (label, instance_counts(...) result). Each legend entry
    also shows the share of molecules containing the group at all.
    """
    series = [(lab, d) for lab, d in series if d["n_valid"]]
    if not series:
        return _empty("No valid molecules to search")
    all_k = sorted({k for _, d in series for k in d["per_count"]})
    if not all_k:
        return _empty(f"No molecule contains {group_name}")

    n = len(series)
    x = np.arange(len(all_k))
    width = min(0.85 / n, 0.28)
    shifts = (np.arange(n) - (n - 1) / 2) * width
    fig, ax = plt.subplots(figsize=(max(7.0, 0.8 * len(all_k) + 3), 4.5))
    _style(ax)
    cyc = _cycle()
    for i, (label, d) in enumerate(series):
        pct = np.array([d["per_count"].get(k, 0) for k in all_k]) / d["n_valid"] * 100
        any_pct = sum(d["per_count"].values()) / d["n_valid"] * 100
        ax.bar(x + shifts[i], pct, width, color=cyc[i % len(cyc)],
               edgecolor="black", linewidth=0.6, alpha=0.88, zorder=3,
               label=f"{label} ({any_pct:.1f}% have it)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in all_k])
    ax.set_xlabel(f"Instances of {group_name} in molecule", fontsize=12)
    ax.set_ylabel("Share of valid molecules (%)", fontsize=12)
    ax.margins(x=0.02)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def _bucket(counts: list[int]) -> dict[str, int]:
    """Number of molecules with exactly 1, 2, 3 or 4+ rings of a type."""
    c = Counter(counts)
    out = {"1": c[1], "2": c[2], "3": c[3]}
    out["4+"] = sum(v for k, v in c.items() if k >= 4)
    return out


def ring_types_plot(series: list[tuple[str, dict]]) -> Figure:
    """One panel per ring category (none / aromatic / unsaturated
    aliphatic / saturated); in each, one stacked bar per dataset showing
    the share of molecules with 1, 2, 3 or 4+ rings of that type.

    series: list of (label, misc_stats(...) result).
    """
    series = [(lab, d) for lab, d in series if d["n_rings"]]
    if not series:
        return _empty("No valid molecules")

    labels = [lab for lab, _ in series]
    x = np.arange(len(series))
    count_colors = dict(zip(_COUNT_KEYS, ["#F2A541", "#E4572E", "#A1286A", "#4B1D3F"]))
    none_color = "#5B8DB8"

    fig, axes = plt.subplots(2, 2, figsize=(7, 6), sharex=True, sharey=True)
    axes = axes.ravel()
    # "none" panel: molecules with no rings at all.
    ax = axes[0]
    _style(ax)
    none = [d["n_rings"].count(0) / len(d["n_rings"]) * 100 for _, d in series]
    ax.bar(x, none, 0.7, color=none_color, edgecolor="black", linewidth=0.6,
           zorder=3, label="0 rings")
    ax.set_title("no rings", fontsize=11)

    for ax, rtype in zip(axes[1:], RING_TYPES):
        _style(ax)
        bottoms = np.zeros(len(series))
        for key in _COUNT_KEYS:
            h = np.array([
                _bucket(d["by_type"][rtype])[key] / len(d["n_rings"]) * 100
                for _, d in series
            ])
            ax.bar(x, h, 0.7, bottom=bottoms, color=count_colors[key],
                   edgecolor="black", linewidth=0.6, zorder=3,
                   label=f"{key} ring{'s' if key != '1' else ''}")
            bottoms += h
        ax.set_title(rtype, fontsize=11)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 100)
        _pad_x(ax, len(series))
    for ax in axes[::2]:
        ax.set_ylabel("Share of molecules (%)", fontsize=10)

    handles = axes[0].get_legend_handles_labels()[0] + axes[1].get_legend_handles_labels()[0]
    names = axes[0].get_legend_handles_labels()[1] + axes[1].get_legend_handles_labels()[1]
    fig.legend(handles, names, loc="upper center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def ihd_barplot(series: list[tuple[str, dict]]) -> Figure:
    """Average index of hydrogen deficiency (degree of unsaturation) per
    dataset, with a standard-deviation whisker."""
    series = [(lab, d) for lab, d in series if d["ihd"]]
    if not series:
        return _empty("No valid molecules")
    means = [float(np.mean(d["ihd"])) for _, d in series]
    stds = [float(np.std(d["ihd"])) for _, d in series]
    x = np.arange(len(series))
    cyc = _cycle()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _style(ax)
    bars = ax.bar(x, means, 0.6, yerr=stds, capsize=4,
                  color=[cyc[i % len(cyc)] for i in range(len(series))],
                  edgecolor="black", linewidth=0.6, alpha=0.88, zorder=3)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, 0.02 * max(means + [1]), f"{v:.2f}",
                ha="center", va="bottom", fontsize=9, color="white", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in series], rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Average IHD per molecule", fontsize=12)
    _pad_x(ax, len(series))
    fig.tight_layout()
    return fig
