"""Plots for the Novelty step's artifact.

Three figures, each taking `series`: a list of (label, path) pairs
pointing at the `<name>_novelty.json` files WriteNovelty writes, the same
shape `plots/geometry.py` uses. Comparing databases is a file read, not a
pipeline run.

No Streamlit imports here, as in the rest of plots/.

The two directions
------------------
Every figure below reads one or both of:

  fidelity  `max_ref_tanimoto`, one value per GENERATED molecule -- its
            nearest reference neighbour.
  coverage  `max_gen_tanimoto`, one value per REFERENCE molecule -- its
            nearest generated neighbour.

They are the row and column maxima of the same similarity matrix and
have different denominators, so they are never plotted as raw counts
against each other (see `paired_distributions`).

Colour follows `plots/geometry.py`'s validated categorical order,
assigned per dataset and never cycled, so adding or removing a dataset
does not repaint the others.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .geometry import GRID, MUTED, TEXT, _empty, _style, colour, dash

# Thresholds worth sweeping. Below 0.5 two organic molecules are similar
# by accident of ECFP sparsity; above 1.0 nothing is left.
SWEEP = np.linspace(0.5, 1.0, 51)


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def load_novelty(path: str | Path) -> dict:
    """One <name>_novelty.json."""
    return json.loads(Path(path).read_text())


def _fidelity(doc: dict) -> np.ndarray:
    """max_ref_tanimoto with the Nones dropped.

    None marks a molecule outside the measured population -- invalid, a
    duplicate, or unfingerprintable -- not a similarity of zero, so these
    must be removed rather than treated as 0.0.
    """
    vals = doc.get("fidelity", {}).get("max_ref_tanimoto", []) or []
    return np.asarray([v for v in vals if v is not None], dtype=float)


def _coverage(doc: dict) -> np.ndarray:
    vals = doc.get("coverage", {}).get("max_gen_tanimoto", []) or []
    return np.asarray([v for v in vals if v is not None], dtype=float)


def _threshold_of(docs: list[dict]) -> float | None:
    """The threshold these runs agree on, or None if they disagree."""
    seen = {d["summary"].get("tanimoto_threshold") for d in docs}
    seen.discard(None)
    return seen.pop() if len(seen) == 1 else None


def _n_used(docs: list[dict]) -> str:
    """How big a reference sample each run measured against.

    Shown on every figure that reports a fraction: near-duplication is
    not comparable across different n_used at all, and coverage is only
    an unbiased estimate of the same quantity.
    """
    out = []
    for d in docs:
        ref = d["summary"].get("reference") or {}
        n_used, n_total = ref.get("n_used"), ref.get("n_total")
        if n_used is None:
            continue
        out.append(f"{n_used:,} of {n_total:,}" if ref.get("subsampled")
                   else f"all {n_total:,}")
    uniq = sorted(set(out))
    if not uniq:
        return ""
    return uniq[0] if len(uniq) == 1 else " / ".join(uniq) + "  (differ!)"


def _unconfigured(series: list[tuple[str, str]]) -> bool:
    """True when no listed run had a reference set configured."""
    return all((load_novelty(p)["summary"].get("reference") is None)
               for _, p in series)


_NO_REF = ("No reference set configured.\n"
           "Set one in the sidebar and re-run to measure novelty.")


# ---------------------------------------------------------------------------
# 1. Paired distributions
# ---------------------------------------------------------------------------
def paired_distributions(series: list[tuple[str, str]]) -> Figure:
    """Small multiples: fidelity and coverage per model, shared axes.

    Densities, not counts. The two series have different denominators --
    fidelity is over generated molecules, coverage over reference
    molecules -- and those set sizes differ (18,000 generated against
    20,000 sampled, or against 127,722 unsampled). Raw counts would make
    the taller curve mean nothing but "this set is bigger".

    Reading it: mass piled against x=1 on the fidelity curve is
    memorisation. Mass near 0 on the coverage curve is reference
    chemistry the model never reached.
    """
    if not series:
        return _empty("Pick at least one dataset")
    if _unconfigured(series):
        return _empty(_NO_REF)

    docs = [(lab, load_novelty(p)) for lab, p in series]
    n = len(docs)
    bins = np.linspace(0.0, 1.0, 41)

    fig, axes = plt.subplots(1, n, figsize=(max(4.2 * n, 5.0), 4.2),
                             sharex=True, sharey=True, squeeze=False)
    for i, (ax, (label, doc)) in enumerate(zip(axes[0], docs)):
        _style(ax)
        fid, cov = _fidelity(doc), _coverage(doc)
        if fid.size:
            ax.hist(fid, bins=bins, histtype="step", linewidth=2.0,
                    color=colour(i), linestyle="solid", density=True, zorder=3,
                    label=f"fidelity  (n={fid.size:,})")
        if cov.size:
            ax.hist(cov, bins=bins, histtype="step", linewidth=2.0,
                    color=colour(i), linestyle=(0, (5, 2)), density=True,
                    zorder=3, label=f"coverage  (n={cov.size:,})")
        if not fid.size and not cov.size:
            ax.text(0.5, 0.5, "no values", ha="center", va="center",
                    color=MUTED, transform=ax.transAxes)
        ax.set_title(label, fontsize=10, color=TEXT)
        ax.set_xlabel("Max Tanimoto", fontsize=10, color=TEXT)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0][0].set_ylabel("Density", fontsize=11, color=TEXT)
    axes[0][0].set_xlim(0.0, 1.0)

    note = _n_used([d for _, d in docs])
    fig.suptitle(
        "Nearest-neighbour similarity, both directions"
        + (f"   ·   reference: {note}" if note else ""),
        fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Fidelity-coverage scatter
# ---------------------------------------------------------------------------
def fidelity_coverage(series: list[tuple[str, str]],
                      threshold: float | None = None) -> Figure:
    """One point per model: coverage against near-duplication.

    The headline figure. A single novelty number cannot separate
    "memorises a narrow slice" from "explores narrowly" from "explores
    broadly"; these two axes can:

        high near-dup, low coverage   -> memorising a narrow slice
        low near-dup,  low coverage   -> exploring narrowly (off in its
                                         own corner of the space)
        low near-dup,  high coverage  -> exploring broadly  <- desirable

    `threshold` recomputes both fractions from the stored vectors, so the
    plot can be moved off the run's own cutoff without re-running the
    scan. With None, the fractions recorded in each summary are used.
    """
    if not series:
        return _empty("Pick at least one dataset")
    if _unconfigured(series):
        return _empty(_NO_REF)

    docs = [(lab, load_novelty(p)) for lab, p in series]
    used = threshold if threshold is not None else _threshold_of(
        [d for _, d in docs])

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _style(ax)
    ax.grid(axis="x", **GRID)

    for i, (label, doc) in enumerate(docs):
        if used is None:
            x = doc["summary"].get("coverage_fraction") or 0.0
            y = doc["summary"].get("near_dup_fraction") or 0.0
        else:
            fid, cov = _fidelity(doc), _coverage(doc)
            # near_dup_fraction's denominator is the unique count, not
            # the number of scanned molecules; match the step exactly.
            denom = doc["summary"].get("unique_count") or fid.size
            y = (float((fid >= used).sum()) / denom) if denom else 0.0
            x = (float((cov >= used).mean())) if cov.size else 0.0
        ax.scatter([100 * x], [100 * y], s=130, color=colour(i), zorder=4,
                   edgecolor="white", linewidth=1.5, label=label)
        ax.annotate(label, (100 * x, 100 * y), textcoords="offset points",
                    xytext=(9, 5), fontsize=9, color=TEXT)

    ax.set_xlabel("Reference coverage (% of reference molecules matched)",
                  fontsize=11, color=TEXT)
    ax.set_ylabel("Near-duplicates (% of unique generated)",
                  fontsize=11, color=TEXT)
    note = _n_used([d for _, d in docs])
    bits = []
    if used is not None:
        bits.append(f"Tanimoto ≥ {used:g}")
    if note:
        bits.append(f"reference: {note}")
    ax.set_title("Fidelity vs coverage" + ("   ·   " + "   ·   ".join(bits)
                                           if bits else ""),
                 fontsize=11, color=TEXT)
    ax.text(0.99, 0.02, "broad exploration →\n↓ less memorisation",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color=MUTED)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Threshold sweep
# ---------------------------------------------------------------------------
def threshold_sweep(series: list[tuple[str, str]],
                    direction: str = "fidelity") -> Figure:
    """Fraction at or above each threshold, one line per model.

    Each point on the scatter above is one reading off this curve.

    What it is for: 0.9 is a judgement call, not a principled cutoff. If
    two models' curves cross inside this range, the scatter's ordering
    depends entirely on where the threshold was set, and that has to be
    said out loud -- so the figure checks and says it. If they never
    cross, the ranking is safe at any threshold in range.

    `direction` is an option rather than both being drawn: coverage is
    far less threshold-sensitive, and two directions x four models is
    eight lines for little gain.
    """
    if not series:
        return _empty("Pick at least one dataset")
    if _unconfigured(series):
        return _empty(_NO_REF)

    docs = [(lab, load_novelty(p)) for lab, p in series]
    pick = _coverage if direction == "coverage" else _fidelity

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    _style(ax)
    curves = []
    for i, (label, doc) in enumerate(docs):
        vals = pick(doc)
        if not vals.size:
            continue
        # Sort once, then searchsorted per threshold: no chemistry, and
        # milliseconds even at 100k values.
        arr = np.sort(vals)
        frac = 1.0 - np.searchsorted(arr, SWEEP, side="left") / arr.size
        curves.append((label, frac))
        ax.plot(SWEEP, 100 * frac, linewidth=2.0, color=colour(i),
                linestyle=dash(i), zorder=3, label=f"{label}  (n={arr.size:,})")
    if not curves:
        return _empty("No similarity values in these runs")

    used = _threshold_of([d for _, d in docs])
    if used is not None and SWEEP[0] <= used <= SWEEP[-1]:
        ax.axvline(used, color=MUTED, linewidth=1.0, linestyle=":", zorder=2)
        ax.text(used, ax.get_ylim()[1], f" {used:g}", fontsize=8.5,
                color=MUTED, va="top")

    what = ("reference molecules matched" if direction == "coverage"
            else "unique generated molecules")
    ax.set_xlabel("Tanimoto threshold", fontsize=11, color=TEXT)
    ax.set_ylabel(f"% of {what} at or above", fontsize=11, color=TEXT)
    ax.set_xlim(SWEEP[0], SWEEP[-1])
    ax.set_ylim(0, 105)
    ax.set_title(f"Threshold sensitivity — {direction}", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9)

    crossed = _crossings(curves)
    if crossed:
        pairs = ", ".join(f"{a} vs {b}" for a, b in crossed[:3])
        more = "" if len(crossed) <= 3 else f" (+{len(crossed) - 3} more)"
        ax.text(0.5, -0.22,
                f"Curves cross in this range ({pairs}{more}): their ranking "
                f"depends on where the threshold is set.",
                transform=ax.transAxes, ha="center", fontsize=9, color="#b5451b")
    elif len(curves) > 1:
        ax.text(0.5, -0.22,
                "No crossings in this range: the ranking holds at any "
                "threshold shown.",
                transform=ax.transAxes, ha="center", fontsize=9, color=MUTED)
    fig.tight_layout()
    return fig


def _crossings(curves: list[tuple[str, np.ndarray]]) -> list[tuple[str, str]]:
    """Which pairs of curves swap order somewhere in the sweep.

    Named rather than merely counted: "two curves cross" leaves the
    reader checking all of them by eye, and the pair that crosses is
    usually two models that are close everywhere -- which is itself the
    finding.
    """
    out = []
    for a in range(len(curves)):
        for b in range(a + 1, len(curves)):
            d = curves[a][1] - curves[b][1]
            nz = d[np.abs(d) > 1e-12]
            if nz.size and not (nz > 0).all() and not (nz < 0).all():
                out.append((curves[a][0], curves[b][0]))
    return out
