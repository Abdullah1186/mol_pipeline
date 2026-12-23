"""Molecular Analysis Pipeline — Streamlit dashboard.

Run with: streamlit run app.py

Layout:
  Sidebar: session controls, filter criteria + run, plot toggles,
           shared dataset picker, per-plot settings.
  Main:    file uploader, per-file config, metrics CSV, 2-column plot grid.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import subprocess
import sys
import uuid
from pathlib import Path

UPLOADS_ROOT = Path(".uploads")  # repo-local, gitignored

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from ase.data import atomic_masses, atomic_numbers
from ase.db import connect

from pipelines.config import FilterFlags, Input, Params, Reference, dump_params
from pipelines.jobs import read_state
from pipelines.workers import log_once
from pipelines.quick import generate_raw_jsons
from plots.atoms_weight import atom_count_distribution, weight_distribution
from plots.ecomp_bar import bar_average_proportion
from plots.element_dist import _available_elements, element_distribution

# Once per server process: the container limits this instance is under.
# Streamlit re-executes this script on every interaction, so log_once's
# module-level guard is what keeps it to a single line.
log_once("streamlit server")
from plots import geometry as geom_plots
from plots import novelty as nov_plots
from plots.functional_groups import (
    PRESET_GROUPS, instance_counts, instances_barplot, ihd_barplot,
    load_mols, misc_stats, ring_types_plot,
)


st.set_page_config(page_title="Molecular Analysis Dashboard", layout="wide")
st.title("Molecular Analysis Dashboard")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "rows" not in st.session_state:
    st.session_state.rows = {}                # filename -> {dataset, name, path}
if "session_dir" not in st.session_state:
    UPLOADS_ROOT.mkdir(exist_ok=True)
    st.session_state.session_id = uuid.uuid4().hex[:8]
    st.session_state.session_dir = UPLOADS_ROOT / st.session_state.session_id
    st.session_state.session_dir.mkdir(exist_ok=True)
if "raw_jsons" not in st.session_state:
    # (uploaded_filename, dataset, name) -> {"smiles": Path, "ecomp": Path}
    # Rebuilt whenever the (dataset, name) combo for a row changes.
    st.session_state.raw_jsons = {}
if "last_filter_run" not in st.session_state:
    st.session_state.last_filter_run = None   # dict: csv_path, manifest_path, output_dir
if "filter_job" not in st.session_state:
    st.session_state.filter_job = None        # dict while a pipeline run is in flight
if "last_filter_error" not in st.session_state:
    st.session_state.last_filter_error = None
if "reference_file" not in st.session_state:
    # Path to the uploaded reference set, or None. Session state rather
    # than the widget: a file_uploader hands back its file on every
    # rerun, and re-writing a 7 MB (or 155 MB) upload each time is pure
    # waste. It is also the only part AppTest can drive, since it has no
    # file_uploader support.
    st.session_state.reference_file = None


def _wipe_session() -> None:
    """Delete this session's upload dir and reset all caches."""
    shutil.rmtree(st.session_state.session_dir, ignore_errors=True)
    st.session_state.session_dir.mkdir(parents=True, exist_ok=True)
    st.session_state.rows = {}
    st.session_state.raw_jsons = {}
    st.session_state.last_filter_run = None
    st.session_state.filter_job = None
    st.session_state.last_filter_error = None
    st.session_state.reference_file = None


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------
# Rough share of per-file time spent in each long step (from profiling).
# Used to turn per-step (done / total) ticks into one smooth overall bar.
_UPLOAD_WEIGHTS = {"load_db": 1.0}
_FILTER_WEIGHTS = {"load_db": 0.15, "evaluate": 0.60, "write_db": 0.25}


def _mol_count(path) -> int:
    try:
        return connect(str(path)).count()
    except Exception:
        return 0


@st.cache_data(show_spinner=False)
def _dataset_summary(ecomp_path: str, mtime: float) -> dict:
    """Molecule count, mean atom count and mean molecular weight for one
    ecomp.json. Cached on (path, mtime) so reruns don't re-parse the file."""
    data = json.loads(Path(ecomp_path).read_text())[:-1]  # drop trailing total
    n = len(data)
    if not n:
        return {"molecules": 0, "mean_atoms": 0.0, "mean_mw": 0.0}
    atoms = sum(sum(m.values()) for m in data)
    mw = sum(
        atomic_masses[atomic_numbers[sym]] * c for m in data for sym, c in m.items()
    )
    return {"molecules": n, "mean_atoms": atoms / n, "mean_mw": mw / n}


class _ProgressBar:
    """One st.progress bar spanning several files.

    Each file counts in proportion to its molecule count; within a file,
    each stage counts by its weight.
    """

    def __init__(self, verb: str, names: list[str], sizes: list[int],
                 weights: dict[str, float]):
        self.verb = verb
        self.names = names
        self.weights = weights
        self.stages = list(weights)
        total = sum(sizes)
        # Each file's share of the whole job (equal shares if counts unknown).
        self.shares = [s / total if total else 1 / len(sizes) for s in sizes]
        self.offsets = [sum(self.shares[:i]) for i in range(len(sizes))]
        self._last_pct = -1
        self._last_file = -1
        self.bar = st.progress(0.0, text=f"{verb}…")

    def update(self, file_idx: int, stage: str, done: int, total: int) -> None:
        if stage not in self.weights:
            return
        i = self.stages.index(stage)
        within = sum(self.weights[s] for s in self.stages[:i])
        within += self.weights[stage] * (done / total if total else 1.0)
        frac = min(self.offsets[file_idx] + self.shares[file_idx] * within, 1.0)

        # Only redraw when the whole-percent value or the current file changes
        # (the latter so a tiny file's name still shows in the label).
        pct = int(frac * 100)
        if pct == self._last_pct and file_idx == self._last_file:
            return
        self._last_pct = pct
        self._last_file = file_idx
        self.bar.progress(frac, text=(
            f"{self.verb} **{self.names[file_idx]}** "
            f"({file_idx + 1}/{len(self.names)}) · {pct}%"
        ))

    def empty(self) -> None:
        self.bar.empty()


# ---------------------------------------------------------------------------
# Auto-gen for any (fname, dataset, name) combo lacking raw JSONs.
# Runs before the sidebar so the dataset multiselect can see fresh labels.
# ---------------------------------------------------------------------------
if st.session_state.rows:
    _raw_dir = st.session_state.session_dir / "raw"
    _todo = [
        (fname, row) for fname, row in st.session_state.rows.items()
        if (fname, row["dataset"], row["name"]) not in st.session_state.raw_jsons
    ]
    if _todo:
        _pbar = _ProgressBar(
            "Preparing",
            [row["name"] for _, row in _todo],
            [_mol_count(row["path"]) for _, row in _todo],
            _UPLOAD_WEIGHTS,
        )
        for _i, (_fname, _row) in enumerate(_todo):
            _combo = (_fname, _row["dataset"], _row["name"])
            for _stale in [k for k in st.session_state.raw_jsons if k[0] == _fname]:
                _old = st.session_state.raw_jsons.pop(_stale)
                if _old["smiles"] is not None:
                    _old["smiles"].unlink(missing_ok=True)
                _old["ecomp"].unlink(missing_ok=True)
                Path(str(_old["ecomp"]).replace(".ecomp.json", ".smiles.json")).unlink(missing_ok=True)
            _smi, _eco = generate_raw_jsons(
                Input(path=str(_row["path"]), dataset=_row["dataset"], name=_row["name"]),
                _raw_dir,
                on_progress=lambda stage, done, total, _i=_i: _pbar.update(_i, stage, done, total),
            )
            st.session_state.raw_jsons[_combo] = {"smiles": _smi, "ecomp": _eco}
        _pbar.empty()
        # Rerun so the dashboard + sidebar multiselect pick up the fresh
        # entries immediately — without this, the user has to toggle a
        # control to force a rerun.
        st.rerun()


# ---------------------------------------------------------------------------
# Shared across sidebar + main pane: {label: ecomp_json_path}.
# ---------------------------------------------------------------------------
ecomp_options: dict[str, str] = {}
for _combo, _paths in st.session_state.raw_jsons.items():
    ecomp_options[f"{_combo[2]}_raw"] = str(_paths["ecomp"])
if st.session_state.last_filter_run is not None:
    _rd = Path(st.session_state.last_filter_run["output_dir"])
    for _p in sorted(_rd.glob("*_filtered_*.ecomp.json")):
        ecomp_options[_p.name.replace(".ecomp.json", "")] = str(_p)


# Geometry artifacts: {label: path}, labelled by the dataset's own name.
#
# Two places produce them, and the numbers are identical either way --
# Measured by the background job, one per .db, into the session dir.
# The dashboard's filter runs pass geometry=False, so a run dir never
# holds geometry and is not searched.
#
# Labels match ecomp_options exactly ("<name>_raw", "<name>_filtered_VU"),
# so a filtered set is just another series in the same multiselect --
# the same way every other plot compares databases. A filtered .db is an
# ASE .db like any other, so measuring it needs no new machinery and no
# join against the raw set.
GEOMETRY_DIR = Path(st.session_state.session_dir) / "geometry"


def _collect_geometry(d: Path, geo: dict, bonds: dict) -> None:
    if not d.is_dir():
        return
    for p_ in sorted(d.glob("*_geometry.json")):
        geo[p_.name[: -len("_geometry.json")]] = str(p_)
    for p_ in sorted(d.glob("*_bonds.csv")):
        bonds[p_.name[: -len("_bonds.csv")]] = str(p_)


geometry_options: dict[str, str] = {}
bonds_options: dict[str, str] = {}
_collect_geometry(GEOMETRY_DIR, geometry_options, bonds_options)


# {label: (db_path, dataset)} for everything geometry CAN be measured on.
# Built from the same two places ecomp_options is, so the labels agree.
geometry_sources: dict[str, tuple[str, str]] = {}
for _fname, _row in st.session_state.rows.items():
    geometry_sources[f"{_row['name']}_raw"] = (str(_row["path"]), _row["dataset"])
if st.session_state.last_filter_run is not None:
    _fd = Path(st.session_state.last_filter_run["output_dir"])
    _by_name = {r["name"]: r for r in st.session_state.rows.values()}
    for _lab in ecomp_options:
        if "_filtered_" not in _lab:
            continue
        # The ecomp label is the filtered .db's stem, by construction in
        # runner.py (WriteJSONs uses Path(filtered_db_name(...)).stem).
        _db = _fd / f"{_lab}.db"
        _src = _by_name.get(_lab.split("_filtered_")[0])
        # No .db when a filter kept nothing: WriteDB returns early.
        if _db.exists() and _src is not None:
            geometry_sources[_lab] = (str(_db), _src["dataset"])


# Novelty artifacts: {label: path}. Unlike geometry there is no
# standalone job for these -- the Tanimoto scan needs the reference set,
# which is a filter-run parameter, so they only appear after a run.
novelty_options: dict[str, str] = {}
if st.session_state.last_filter_run is not None:
    _nd = Path(st.session_state.last_filter_run["output_dir"])
    for _p in sorted(_nd.glob("*_novelty.json")):
        novelty_options[_p.name[: -len("_novelty.json")]] = str(_p)


def _smiles_path(label: str) -> str | None:
    """smiles.json for a dataset label, or None if not written yet.
    Raw uploads skip SMILES by default (see generate_raw_jsons); filtered
    runs always write them next to the ecomp.json."""
    p = Path(ecomp_options[label].replace(".ecomp.json", ".smiles.json"))
    return str(p) if p.exists() else None


def _raw_combo(label: str):
    """(fname, dataset, name) key in raw_jsons for a '<name>_raw' label."""
    for combo in st.session_state.raw_jsons:
        if f"{combo[2]}_raw" == label:
            return combo
    return None


# ---------------------------------------------------------------------------
# SMILES generation for raw uploads, in background processes.
# Streamlit aborts the script on every widget click, so the work can't run
# inline. It used to run in a thread, but the SMILES pass is CPU-bound
# Python and a thread shares the GIL with the server and every rerun: 3 QM9
# uploads took 20-44 s for ~12 s of work. Each job is now a separate
# `python -m pipelines.jobs` process (not multiprocessing: see that module's
# docstring); the script only starts jobs and polls their state files.
# ---------------------------------------------------------------------------
_SMILES_WEIGHTS = {"load_db": 0.25, "smiles": 0.75}  # from profiling
_REPO_DIR = Path(__file__).resolve().parent


@st.cache_resource
def _smiles_jobs() -> dict:
    """Process-wide {smiles_path: {"proc", "state", "log"[, "final"]}}."""
    return {}


def _start_smiles_job(jobs: dict, key: str, inp: Input) -> None:
    target = Path(key)
    state = target.with_name(f"_job_{target.stem}.state.json")
    log = target.with_name(f"_job_{target.stem}.log")
    state.unlink(missing_ok=True)  # never read a previous run's state
    with open(log, "wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pipelines.jobs", "smiles",
             inp.path, inp.dataset, inp.name, str(target), str(state)],
            cwd=_REPO_DIR, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=err,
        )
    jobs[key] = {"proc": proc, "state": state, "log": log}


def _job_snapshot(entry: dict) -> dict:
    """Current state of a job as a plain dict. Once the process has exited
    the result is frozen in entry["final"] and its files are removed."""
    if "final" in entry:
        return entry["final"]
    code = entry["proc"].poll()
    snap = read_state(entry["state"])  # read after poll(): final if exited
    if code is None:
        return snap
    if not snap.get("finished"):
        # Died without reaching its finally (killed, segfault, OOM, bad import).
        tail = entry["log"].read_text(errors="replace").strip().splitlines()[-1:]
        snap.update(finished=True, error=(
            f"worker exited unexpectedly (code {code})"
            + (f": {tail[0]}" if tail else "")))
    entry["final"] = snap
    entry["state"].unlink(missing_ok=True)
    if not snap.get("error"):
        entry["log"].unlink(missing_ok=True)  # keep the log of a failure
    return snap


@st.cache_resource
def _filter_jobs() -> dict:
    """Process-wide {run_dir: {"proc", "state", "log"}} for pipeline runs."""
    return {}


def _start_filter_job(params: Params, run_dir: Path) -> dict:
    """Launch `python -m pipelines.jobs run` for `params`. Returns the
    session-state record describing the running job."""
    params_path = dump_params(params, run_dir / "params.yaml")
    state = run_dir / "run.state.json"
    log = run_dir / "run.log"
    with open(log, "wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pipelines.jobs", "run",
             str(params_path), str(state)],
            cwd=_REPO_DIR, stdin=subprocess.DEVNULL,
            stdout=err, stderr=err,
        )
    _filter_jobs()[str(run_dir)] = {"proc": proc, "state": state, "log": log}
    return {
        "run_dir": str(run_dir),
        "csv_path": params.metrics_csv,
        "filters_label": params.filters.applied_label(),
        "names": [inp.name for inp in params.inputs],
        "sizes": [_mol_count(inp.path) for inp in params.inputs],
    }


def _filter_job_snapshot(job: dict) -> dict:
    """State of the running filter job; adds `error` if the worker died
    without reporting one itself."""
    entry = _filter_jobs().get(job["run_dir"])
    if entry is None:  # server restarted out from under the session
        return {"finished": True, "error": "job lost (app restarted)"}
    code = entry["proc"].poll()
    snap = read_state(entry["state"])  # read after poll(): final if exited
    if code is not None and not snap.get("finished"):
        tail = entry["log"].read_text(errors="replace").strip().splitlines()[-1:]
        snap.update(finished=True, error=(
            f"worker exited unexpectedly (code {code})"
            + (f": {tail[0]}" if tail else "")))
    return snap


@st.cache_resource
def _geometry_jobs() -> dict:
    """Process-wide {geometry_json_path: {"proc", "state", "log"}}."""
    return {}


def _start_geometry_job(jobs: dict, key: str, inp: Input,
                        energy_check: bool) -> None:
    target = Path(key)
    state = GEOMETRY_DIR / f"_job_{inp.name}.state.json"
    log = GEOMETRY_DIR / f"_job_{inp.name}.log"
    GEOMETRY_DIR.mkdir(parents=True, exist_ok=True)
    state.unlink(missing_ok=True)  # never read a previous run's state
    with open(log, "wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pipelines.jobs", "geometry",
             inp.path, inp.dataset, inp.name, str(target.parent), str(state),
             "true" if energy_check else "false"],
            cwd=_REPO_DIR, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=err,
        )
    jobs[key] = {"proc": proc, "state": state, "log": log}


def _ensure_geometry(energy_check: bool,
                     labels: list[str]) -> list[tuple[str, dict]]:
    """Start (once) a geometry job for each selected dataset without one.

    `labels` is what the user picked to compare, so a filtered set is
    measured the same way and on the same terms as a raw one -- it is an
    ASE .db like any other. Nothing is measured that is not being looked
    at, which matters because each job is ~40 s per 20,000 molecules.

    Mirrors _ensure_smiles: a failed job is NOT retried automatically,
    because this runs every second and a deterministic failure would
    loop forever. Returns (label, snapshot) for jobs still running or
    failed; an empty list means everything selected has its artifacts.
    """
    jobs = _geometry_jobs()
    for entry in jobs.values():  # reap exited workers
        _job_snapshot(entry)
    pending = []
    for label in labels:
        src = geometry_sources.get(label)
        if src is None or label in geometry_options:
            continue
        db_path, dataset = src
        key = str(GEOMETRY_DIR / f"{label}_geometry.json")
        entry = jobs.get(key)
        snap = _job_snapshot(entry) if entry else None
        if entry is None or (snap.get("finished") and not snap.get("error")
                             and not Path(key).exists()):
            _start_geometry_job(jobs, key, Input(
                path=db_path, dataset=dataset, name=label), energy_check)
            snap = {"stage": "load_db", "done": 0, "total": 0}
        pending.append((label, snap))
    return pending


def _ensure_smiles(labels: list[str]) -> list[tuple[str, dict]]:
    """Start (once) a job for each raw label without SMILES. Returns
    (label, snapshot) for jobs still running or failed."""
    jobs = _smiles_jobs()
    for entry in jobs.values():  # reap exited workers, even ones no longer shown
        _job_snapshot(entry)
    pending = []
    for lab in labels:
        if _smiles_path(lab) is not None:
            continue
        combo = _raw_combo(lab)
        if combo is None:
            continue
        key = ecomp_options[lab].replace(".ecomp.json", ".smiles.json")
        entry = jobs.get(key)
        snap = _job_snapshot(entry) if entry else None
        # Start when there is no job yet, or when one finished cleanly but its
        # output is gone (e.g. deleted). A failed job is NOT restarted on its
        # own: this runs every second, so a deterministic failure would loop.
        if entry is None or (snap.get("finished") and not snap.get("error")
                             and not Path(key).exists()):
            row = st.session_state.rows[combo[0]]
            _start_smiles_job(jobs, key, Input(
                path=str(row["path"]), dataset=row["dataset"], name=row["name"]))
            snap = {"stage": "load_db", "done": 0, "total": 0}
        pending.append((lab, snap))
    return pending


def _job_fraction(job: dict) -> float:
    stages = list(_SMILES_WEIGHTS)
    stage = job.get("stage", "load_db")
    i = stages.index(stage) if stage in stages else 0
    frac = sum(_SMILES_WEIGHTS[s] for s in stages[:i])
    if job.get("total"):
        frac += _SMILES_WEIGHTS[stages[i]] * job["done"] / job["total"]
    return min(frac, 1.0)

# True when at least one dropped file hasn't had its raw JSONs generated yet.
# Used to disable plot controls so the user can't tweak settings that would
# produce an empty / inconsistent dashboard mid-upload.
_uploads_pending = any(
    (fname, row["dataset"], row["name"]) not in st.session_state.raw_jsons
    for fname, row in st.session_state.rows.items()
)
# A plot control is useful once uploads are done AND we actually have options.
_plot_controls_disabled = _uploads_pending or not ecomp_options


# ---------------------------------------------------------------------------
# Sidebar: session, filter criteria, plot toggles, dataset picker, per-plot
# settings. All in-pane plots read these values.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Session")
    st.caption(f"id: `{st.session_state.session_id}`")
    st.caption(f"dir: `{st.session_state.session_dir}`")
    if st.button("Clear uploads", width="stretch"):
        _wipe_session()
        st.rerun()

    st.divider()
    # ----------------------------------------------------------------
    # Reference set. Everything novelty is a prerequisite for: with no
    # reference, Novelty returns all zeros, the CSV's Novel/Novelty
    # columns read 0, Fingerprint short-circuits, and the novelty plots
    # render empty. So it sits above the filter criteria that depend on
    # it rather than below them.
    # ----------------------------------------------------------------
    st.markdown("### Reference set")
    st.caption("Novelty is measured against this. Leave empty to skip it.")
    # An upload, not a path: the deployed container has no filesystem the
    # user can browse, so a path box is unusable there.
    _ref_up = st.file_uploader(
        "Reference file", type=["json", "db"], key="dash_ref_upload",
        help="A *.smiles.json (QM9 is ~7 MB — strongly preferred) or an "
             "ASE *.db (QM9 is 155 MB and costs ~25 s to parse on every "
             "cold start). Any pipeline run writes <name>_raw.smiles.json, "
             "which is exactly this format.",
    )
    if _ref_up is not None:
        _dest = Path(st.session_state.session_dir) / f"reference_{_ref_up.name}"
        # Written once: the uploader re-offers the same file every rerun.
        if not _dest.exists() or _dest.stat().st_size != _ref_up.size:
            _dest.write_bytes(_ref_up.getbuffer())
        st.session_state.reference_file = str(_dest)

    ref_path = st.session_state.reference_file or ""
    reference_selected: Reference | None = None
    ref_problem: str | None = None
    if ref_path:
        if not Path(ref_path).exists():
            ref_problem = "The uploaded reference is no longer on disk."
            st.session_state.reference_file = None
        elif not (ref_path.endswith(".json") or ref_path.endswith(".db")):
            ref_problem = "Must be a *.smiles.json or an ASE *.db."
    if ref_problem:
        st.caption(f":red[{ref_problem}]")
    elif ref_path:
        _mb = Path(ref_path).stat().st_size / 1e6
        st.caption(f"Using `{Path(ref_path).name}` ({_mb:,.1f} MB)")
        if st.button("Remove reference", key="dash_ref_clear",
                     width="stretch"):
            Path(ref_path).unlink(missing_ok=True)
            st.session_state.reference_file = None
            st.rerun()
        ref_dataset = st.selectbox(
            "Reference dataset", ["qm9", "drugs"], key="dash_ref_dataset",
            help="Atom encoder used when the path is a .db. Ignored for JSON.")
        ref_threshold = st.slider(
            "Tanimoto threshold", min_value=0.5, max_value=1.0, value=0.9,
            step=0.01, key="dash_ref_threshold",
            help="At or above this, a generated molecule counts as a "
                 "near-duplicate of the reference (and a reference "
                 "molecule counts as covered).")
        ref_all = st.checkbox(
            "Use all reference molecules", value=False, key="dash_ref_all",
            help="Off: sample the reference for the Tanimoto scan. The "
                 "scan is linear in sample size, so this is the cost knob.")
        ref_max = None
        if not ref_all:
            ref_max = int(st.number_input(
                "Max reference molecules", min_value=100, max_value=1_000_000,
                value=20000, step=1000, key="dash_ref_max",
                help="Near-duplicate rates are only comparable between "
                     "runs that used the same value (2.9% at 5,000, 8.1% "
                     "at 20,000). Coverage is not affected this way."))
        reference_selected = Reference(
            path=ref_path, dataset=ref_dataset,
            tanimoto_threshold=ref_threshold, max_molecules=ref_max,
        )

    st.divider()
    st.markdown("### Filter criteria")
    f_valid = st.checkbox("Validity", value=True,
                          help="Keep RDKit-sanitisable mols.")
    f_unique = st.checkbox("Uniqueness", value=True, disabled=not f_valid,
                           help="Keep first SMILES. Requires Validity.")
    if not f_valid:
        f_unique = False
    f_even = st.checkbox("Even electrons", value=False,
                         help="Drop odd-electron molecules.")
    # Disabled without a reference, the same way Uniqueness is disabled
    # without Validity: is_novel is all-False then, so ticking it would
    # delete every molecule in the set.
    f_novel = st.checkbox(
        "Novelty", value=False, disabled=reference_selected is None,
        help="Keep only molecules absent from the reference set. "
             "Needs a reference path above.")
    if reference_selected is None:
        f_novel = False
    filters_selected = FilterFlags(valid=f_valid, unique=f_unique,
                                   even_electrons=f_even, novel=f_novel)
    st.caption(f"applied = `{filters_selected.applied_label()}`")

    st.divider()
    st.markdown("### Plots")
    if _uploads_pending:
        st.caption("Preparing uploads — plots unlock when ready.")
    elif not ecomp_options:
        st.caption("Drop a .db file to enable.")
    # All plots start enabled; checkboxes stay disabled until uploads are done.
    show_bar = st.checkbox(
        "Average atom proportion (bar)",
        value=True, disabled=_plot_controls_disabled, key="dash_show_bar",
    )
    show_elem = st.checkbox(
        "Element distribution",
        value=True, disabled=_plot_controls_disabled, key="dash_show_elem",
    )
    show_atoms_wt = st.checkbox(
        "Atom count & molecular weight",
        value=True, disabled=_plot_controls_disabled, key="dash_show_atoms_wt",
    )
    # These need SMILES, which raw uploads don't generate up front, so they
    # start off: enabling one runs a one-off RDKit pass per raw dataset.
    show_fg = st.checkbox(
        "Functional group instances",
        value=False, disabled=_plot_controls_disabled, key="dash_show_fg",
        help="Needs SMILES: generated once per raw dataset on first use.",
    )
    show_misc = st.checkbox(
        "Ring types & IHD",
        value=False, disabled=_plot_controls_disabled, key="dash_show_misc",
        help="Needs SMILES: generated once per raw dataset on first use.",
    )
    # Off by default: ticking it starts the measurement, which costs
    # ~40 s per 20k molecules locally and minutes on a small container.
    # The user should opt into that, not discover it.
    show_geom = st.checkbox(
        "Geometry (PoseBusters, strain, bonds)",
        value=False, disabled=_plot_controls_disabled,
        key="dash_show_geom",
        help="Measured on the raw molecules in the background the first "
             "time you tick this; no filter run needed. Cached afterwards.",
    )
    # Unlike geometry there is no standalone job: the scan needs the
    # reference set, which is a filter-run parameter.
    show_nov = st.checkbox(
        "Novelty (fidelity & coverage)",
        value=False, disabled=not novelty_options,
        key="dash_show_nov",
        help=("Set a reference path above and run the filter pipeline to "
              "produce these." if not novelty_options else
              "Nearest-neighbour similarity to the reference set, in "
              "both directions."),
    )

    st.markdown("### Datasets to compare")
    if _plot_controls_disabled:
        picked_labels: list[str] = []
        # Show a disabled, empty-looking placeholder so the layout doesn't jump.
        st.multiselect(
            "Datasets", options=[], default=[],
            disabled=True, key="dash_datasets_placeholder",
            label_visibility="collapsed",
        )
    else:
        picked_labels = st.multiselect(
            "Datasets",
            options=list(ecomp_options),
            default=list(ecomp_options),
            key="dash_datasets",
            label_visibility="collapsed",
        )

    # Per-plot settings (shown only when the relevant plot is enabled)
    picked_series = [(lab, ecomp_options[lab]) for lab in picked_labels]
    element_sym = None
    element_style = "histogram"
    if show_elem and not _plot_controls_disabled:
        st.markdown("### Element plot")
        _elements = _available_elements(picked_series) if picked_series else []
        if _elements:
            element_sym = st.selectbox("Element", _elements, key="dash_el_sym")
            element_style = st.radio(
                "Style", ["histogram", "histogram+kde"],
                horizontal=True, key="dash_el_style",
            )
        else:
            st.caption("Pick a dataset first.")

    atoms_wt_which = "Both"
    if show_atoms_wt and not _plot_controls_disabled:
        st.markdown("### Atom/weight plot")
        atoms_wt_which = st.radio(
            "Quantity", ["Atom count", "Molecular weight", "Both"],
            index=2, key="dash_aw_which",
        )

    geom_energy = False
    geom_picked: list = []
    geom_bonds_picked: list = []
    geom_bond_key = None
    if show_geom:
        geom_energy = st.checkbox(
            "Include strain-energy ratio check", value=False,
            key="dash_geom_energy",
            help="PoseBusters' energy_ratio module. ~16x slower for a "
                 "check that passed on every molecule measured so far.")
    if show_geom and geometry_options:
        st.markdown("### Geometry plots")
        _labels = st.multiselect(
            "Runs", options=list(geometry_options),
            default=list(geometry_options), key="dash_geom_runs")
        geom_picked = [(lab, geometry_options[lab]) for lab in _labels]
        geom_bonds_picked = [(lab, bonds_options[lab]) for lab in _labels
                             if lab in bonds_options]
        if geom_bonds_picked:
            _keys = geom_plots.available_bond_keys(geom_bonds_picked)
            if _keys:
                geom_bond_key = st.selectbox("Bond type", _keys,
                                             key="dash_geom_bond")

    nov_picked: list = []
    nov_threshold = None
    nov_direction = "fidelity"
    if show_nov and novelty_options:
        st.markdown("### Novelty plots")
        _nlabels = st.multiselect(
            "Runs", options=list(novelty_options),
            default=list(novelty_options), key="dash_nov_runs")
        nov_picked = [(lab, novelty_options[lab]) for lab in _nlabels]
        # Recomputed from the stored per-molecule vectors, so the cutoff
        # can be moved without re-running the scan.
        nov_threshold = st.slider(
            "Scatter threshold", min_value=0.5, max_value=1.0, value=0.9,
            step=0.01, key="dash_nov_threshold",
            help="Re-cuts the stored similarities; no re-run needed.")
        nov_direction = st.radio(
            "Sweep direction", ["fidelity", "coverage"], horizontal=True,
            key="dash_nov_direction",
            help="Coverage is far less threshold-sensitive, so the two "
                 "are drawn one at a time rather than eight lines at once.")

    fg_name, fg_smarts = None, None
    if show_fg and not _plot_controls_disabled:
        st.markdown("### Functional group plot")
        _choice = st.selectbox(
            "Group", [*PRESET_GROUPS, "Custom SMARTS"], key="dash_fg_choice",
        )
        if _choice == "Custom SMARTS":
            fg_smarts = st.text_input(
                "SMARTS", value="[OX2H]", key="dash_fg_smarts",
            ).strip() or None
            fg_name = fg_smarts
        else:
            fg_name, fg_smarts = _choice, PRESET_GROUPS[_choice]
            st.caption(f"SMARTS: `{fg_smarts}`")



# ---------------------------------------------------------------------------
# Tabs: Filter | Dashboard. Both share st.session_state set up above.
# ---------------------------------------------------------------------------
tab_upload, tab_filter, tab_dashboard = st.tabs(["Upload", "Filter", "Dashboard"])

with tab_upload:
    # ---------------------------------------------------------------------------
    # 1. Upload
    # ---------------------------------------------------------------------------
    st.subheader("1. Drop ASE .db files")
    uploaded = st.file_uploader(
        "Drop one or more .db files",
        type=["db"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded:
        _new_rows = False
        for f in uploaded:
            if f.name in st.session_state.rows:
                continue
            dest = st.session_state.session_dir / f.name
            dest.write_bytes(f.getbuffer())
            st.session_state.rows[f.name] = {
                "dataset": "qm9",
                "name": Path(f.name).stem,
                "path": dest,
            }
            _new_rows = True
        # Nested-dict mutations don't trigger Streamlit reruns on their own,
        # so force one so the sidebar + auto-gen see the new rows immediately.
        if _new_rows:
            st.rerun()


    # ---------------------------------------------------------------------------
    # 2. Per-file config
    # ---------------------------------------------------------------------------
    st.subheader("2. Per-file configuration")
    if not st.session_state.rows:
        st.info("Drop files above to configure them.")
    else:
        h1, h2, h3, h4 = st.columns([3, 2, 3, 1])
        h1.markdown("**File**")
        h2.markdown("**Dataset**")
        h3.markdown("**Name**")
        h4.markdown("**Remove**")
        for fname in list(st.session_state.rows):
            row = st.session_state.rows[fname]
            c1, c2, c3, c4 = st.columns([3, 2, 3, 1])
            c1.text(fname)
            row["dataset"] = c2.selectbox(
                "dataset", ["qm9", "drugs"],
                index=["qm9", "drugs"].index(row["dataset"]),
                key=f"ds_{fname}", label_visibility="collapsed",
            )
            row["name"] = c3.text_input(
                "name", value=row["name"],
                key=f"nm_{fname}", label_visibility="collapsed",
            )
            if c4.button("✕", key=f"rm_{fname}"):
                row["path"].unlink(missing_ok=True)
                # Drop this file's raw JSON entries + files from disk.
                for key in [k for k in st.session_state.raw_jsons if k[0] == fname]:
                    paths = st.session_state.raw_jsons.pop(key)
                    if paths["smiles"] is not None:
                        paths["smiles"].unlink(missing_ok=True)
                    paths["ecomp"].unlink(missing_ok=True)
                    Path(str(paths["ecomp"]).replace(".ecomp.json", ".smiles.json")).unlink(missing_ok=True)
                del st.session_state.rows[fname]
                if not st.session_state.rows:
                    _wipe_session()
                st.rerun()



with tab_filter:
    # ---------------------------------------------------------------------------
    # 3. Run filter pipeline + view metrics CSV.
    # Filter flags come from the sidebar.
    # ---------------------------------------------------------------------------
    st.subheader("3. Run filter pipeline")
    filter_run_disabled = (not st.session_state.rows
                           or st.session_state.filter_job is not None)
    if filter_run_disabled:
        st.caption("Drop at least one file in the **Upload** tab to enable.")
    else:
        st.caption(f"Will apply: `{filters_selected.applied_label()}` (change in sidebar).")
    filter_run_clicked = st.button(
        "Run filter pipeline",
        type="primary",
        disabled=filter_run_disabled,
        key="filter_section_run",
    )

    if filter_run_clicked:
        run_dir = Path(tempfile.mkdtemp(prefix="filter_", dir=st.session_state.session_dir))
        params = Params(
            filters=filters_selected,
            inputs=tuple(
                Input(path=str(r["path"]), dataset=r["dataset"], name=r["name"])
                for r in st.session_state.rows.values()
            ),
            output_dir=str(run_dir),
            metrics_csv=str(run_dir / "molecular_metrics.csv"),
            artifacts_dir=str(run_dir / "artifacts"),
            reference=reference_selected,
            # Never from the UI's filter run. Geometry filters nothing:
            # ComputeGeometry runs at step 3e on the raw molecule set,
            # before apply_filters, and no step downstream reads its
            # output. It was 83% of a run (166s of 200s over four 20k
            # DBs) for artifacts the run itself never looks at.
            #
            # The geometry plot checkbox measures it instead, in a
            # background job that leaves the rest of the dashboard
            # usable, and `test_job_numbers_match_the_pipeline` pins the
            # two paths to identical output. The CLI and library keep
            # the in-pipeline step: Params.geometry still defaults True.
            geometry=False,
        )
        st.session_state.last_filter_error = None
        st.session_state.filter_job = _start_filter_job(params, run_dir)
        st.rerun()

    # A run in flight: poll its state file once a second. The work is in
    # another process, so clicking around the dashboard can't disturb it.
    if st.session_state.filter_job is not None:
        @st.fragment(run_every=1.0)
        def _filter_progress() -> None:
            job = st.session_state.filter_job
            if job is None:
                return
            snap = _filter_job_snapshot(job)
            if snap.get("finished"):
                st.session_state.filter_job = None
                if snap.get("error"):
                    st.session_state.last_filter_error = snap["error"]
                else:
                    st.session_state.last_filter_run = {
                        "csv_path": job["csv_path"],
                        "manifest_path": snap.get("manifest_path", ""),
                        "output_dir": job["run_dir"],
                        "filters_label": job["filters_label"],
                    }
                st.rerun(scope="app")  # pick up the new filtered JSONs
            bar = _ProgressBar("Filtering", job["names"], job["sizes"],
                               _FILTER_WEIGHTS)
            bar.update(snap.get("file_idx", 0), snap.get("stage", "load_db"),
                       snap.get("done", 0), snap.get("total", 0))
        _filter_progress()

    if st.session_state.last_filter_error:
        st.error(f"Filter run failed — {st.session_state.last_filter_error}")

    if st.session_state.last_filter_run is not None:
        lr = st.session_state.last_filter_run
        with st.expander("Metrics CSV", expanded=True):
            st.dataframe(pd.read_csv(lr["csv_path"]), width="stretch")
        with st.expander("Manifest (per-step lineage)"):
            m = json.loads(Path(lr["manifest_path"]).read_text())
            st.caption(
                f"run_id={m['run_id']}  params_hash={m['params_hash']}  "
                f"records={len(m['records'])}  filters={lr['filters_label']}"
            )
            st.dataframe(pd.DataFrame(m["records"]), width="stretch")


    # ---------------------------------------------------------------------------
    # Dashboard: summary cards + a 2-column grid of the plots enabled in the
    # sidebar. Plots auto-render whenever any sidebar control changes.
    # ---------------------------------------------------------------------------
    # Every tile uses the same compact size so the grid lines up and the
    # whole dashboard fits on (roughly) one screen.
    _TILE_SIZE = (7.0, 4.0)

    def _download_fig(fig, filename: str, key: str) -> None:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        st.download_button(
            "Download PNG", data=buf.getvalue(),
            file_name=filename, mime="image/png", key=key,
        )

    def _show(title: str, fig, filename: str, key: str, size=_TILE_SIZE,
              rect=(0, 0, 1, 1)) -> None:
        st.markdown(f"**{title}**")
        fig.set_size_inches(*size)
        fig.tight_layout(rect=rect)  # rect leaves room for figure legends
        st.pyplot(fig, width="stretch")
        _download_fig(fig, filename, key)
        plt.close(fig)  # free memory: Streamlit reruns build fresh figures

    def _render_bar() -> None:
        _show("Average atom proportion", bar_average_proportion(picked_series),
              "ecomp_bar.png", "dl_bar")

    def _render_element() -> None:
        _show(f"Element distribution — {element_sym}",
              element_distribution(picked_series, element_sym, style=element_style),
              f"element_dist_{element_sym}.png", "dl_el")

    def _render_atom_count() -> None:
        _show("Atom count per molecule", atom_count_distribution(picked_series),
              "atom_count_kde.png", "dl_atoms")

    def _render_weight() -> None:
        _show("Molecular weight (g/mol)", weight_distribution(picked_series),
              "molecular_weight_kde.png", "dl_weight")

    # RDKit parsing is the slow part, so the parsed molecules are cached
    # per file (keyed on mtime) and the per-plot stats on top of that.
    @st.cache_resource(show_spinner=False, max_entries=16)
    def _mols(smiles_path: str, mtime: float):
        return load_mols(smiles_path)

    @st.cache_data(show_spinner=False)
    def _fg_counts(smiles_path: str, mtime: float, smarts: str) -> dict:
        return instance_counts(_mols(smiles_path, mtime), smarts)

    @st.cache_data(show_spinner=False)
    def _misc(smiles_path: str, mtime: float) -> dict:
        return misc_stats(_mols(smiles_path, mtime))

    def _smiles_series(fn) -> list:
        out = []
        for lab, _ in picked_series:
            sp = _smiles_path(lab)
            if sp is not None:
                out.append((lab, fn(sp, Path(sp).stat().st_mtime)))
        return out

    def _render_fg() -> None:
        try:
            with st.spinner("Searching for substructure…"):
                data = _smiles_series(
                    lambda sp, mt: _fg_counts(sp, mt, fg_smarts))
        except ValueError as e:
            st.markdown(f"**Functional group — {fg_name}**")
            st.error(str(e))
            return
        _show(f"Functional group — {fg_name}",
              instances_barplot(data, fg_name),
              "functional_group_instances.png", "dl_fg")

    def _render_rings() -> None:
        with st.spinner("Counting rings…"):
            data = _smiles_series(_misc)
        _show("Ring types per molecule", ring_types_plot(data),
              "ring_types.png", "dl_rings", size=(7.0, 6.0),
              rect=(0, 0, 1, 0.94))

    def _render_ihd() -> None:
        with st.spinner("Computing IHD…"):
            data = _smiles_series(_misc)
        _show("Average index of hydrogen deficiency", ihd_barplot(data),
              "ihd.png", "dl_ihd")


    # Build the list of (title, render_fn) pairs the user has asked for.
    _tiles: list = []
    if show_bar and picked_series:
        _tiles.append(_render_bar)
    if show_elem and picked_series and element_sym is not None:
        _tiles.append(_render_element)
    if show_atoms_wt and picked_series:
        if atoms_wt_which in ("Atom count", "Both"):
            _tiles.append(_render_atom_count)
        if atoms_wt_which in ("Molecular weight", "Both"):
            _tiles.append(_render_weight)
    def _render_pb() -> None:
        _show("PoseBusters pass rates",
              geom_plots.posebusters_pass_rates(geom_picked),
              "posebusters_pass_rates.png", "dl_pb", size=(9.0, 5.0))

    def _render_planarity() -> None:
        _show("Ring planarity", geom_plots.planarity_distribution(geom_picked),
              "ring_planarity.png", "dl_plan")

    def _render_strain() -> None:
        _show("Strain energy", geom_plots.strain_energy_distribution(geom_picked),
              "strain_energy.png", "dl_strain")

    def _render_bonds() -> None:
        _show(f"Bond length deviation — {geom_bond_key}",
              geom_plots.bond_deviation_distribution(geom_bonds_picked,
                                                     geom_bond_key),
              "bond_deviation.png", "dl_bonds")

    def _render_nov_paired() -> None:
        _show("Fidelity & coverage distributions",
              nov_plots.paired_distributions(nov_picked),
              "novelty_distributions.png", "dl_nov_dist", size=(9.0, 4.2))

    def _render_nov_scatter() -> None:
        _show("Fidelity vs coverage",
              nov_plots.fidelity_coverage(nov_picked, nov_threshold),
              "fidelity_coverage.png", "dl_nov_fc")

    def _render_nov_sweep() -> None:
        _show(f"Threshold sweep — {nov_direction}",
              nov_plots.threshold_sweep(nov_picked, nov_direction),
              "threshold_sweep.png", "dl_nov_sweep")

    _smiles_pending = (
        _ensure_smiles([lab for lab, _ in picked_series])
        if (show_fg or show_misc) and picked_series else []
    )
    # Ticking the geometry box is what starts the measurement. Untick it
    # and nothing new is launched; jobs already running are left to
    # finish and their artifacts stay cached for next time.
    _geom_pending = (_ensure_geometry(geom_energy, picked_labels)
                     if show_geom else [])
    if show_geom and geom_picked:
        _tiles.append(_render_pb)
        _tiles.append(_render_planarity)
        _tiles.append(_render_strain)
        if geom_bonds_picked and geom_bond_key:
            _tiles.append(_render_bonds)
    if show_nov and nov_picked:
        # The scatter first: it is the headline, and the other two are
        # what it is read against.
        _tiles.append(_render_nov_scatter)
        _tiles.append(_render_nov_paired)
        _tiles.append(_render_nov_sweep)
    if not _smiles_pending:
        if show_fg and picked_series and fg_smarts:
            _tiles.append(_render_fg)
        if show_misc and picked_series:
            _tiles.append(_render_rings)
            _tiles.append(_render_ihd)


with tab_dashboard:
    st.subheader("Dashboard")

    # Nudge the user over to the Filter tab if they haven't run it yet —
    # that's how `*_filtered_*` entries show up in the dataset multiselect.
    _has_filtered = any("_filtered_" in lab for lab in ecomp_options)
    if ecomp_options and not _has_filtered:
        st.info(
            "Run the filter pipeline in the **Filter** tab to see "
            "filtered datasets alongside the raw ones here."
        )

    if not ecomp_options:
        st.caption("Drop at least one .db file in the **Upload** tab to populate the dashboard.")
    elif not picked_series:
        st.caption("Pick at least one dataset in the sidebar.")
    else:
        # --- Summary cards: one per picked dataset, 4 per row -------------
        _CARDS_PER_ROW = 4
        for _start in range(0, len(picked_series), _CARDS_PER_ROW):
            _cols = st.columns(_CARDS_PER_ROW)
            for _col, (_lab, _path) in zip(_cols, picked_series[_start:_start + _CARDS_PER_ROW]):
                _sm = _dataset_summary(_path, Path(_path).stat().st_mtime)
                # Filtered sets: show how much of the raw set survived.
                _delta = None
                _raw_lab = _lab.split("_filtered_")[0] + "_raw"
                if "_filtered_" in _lab and _raw_lab in ecomp_options:
                    _raw_n = _dataset_summary(
                        ecomp_options[_raw_lab],
                        Path(ecomp_options[_raw_lab]).stat().st_mtime,
                    )["molecules"]
                    if _raw_n:
                        _delta = f"{_sm['molecules'] / _raw_n:.0%} of raw kept"
                with _col.container(border=True):
                    st.metric(_lab, f"{_sm['molecules']:,} mols", delta=_delta,
                              delta_color="off")
                    st.caption(
                        f"avg {_sm['mean_atoms']:.1f} atoms · "
                        f"avg {_sm['mean_mw']:.1f} g/mol"
                    )

        # --- Geometry progress (background jobs) -------------------------
        if _geom_pending:
            @st.fragment(run_every=1.0)
            def _geometry_progress() -> None:
                jobs = _ensure_geometry(geom_energy, picked_labels)
                if not jobs:
                    st.rerun(scope="app")  # all done: pick up the artifacts
                with st.container(border=True):
                    st.markdown("**Measuring geometry**")
                    st.caption(
                        "PoseBusters checks, bond deviations, ring planarity "
                        "and strain energy, on the raw molecules. Runs in the "
                        "background; every other plot stays usable."
                    )
                    for lab, job in jobs:
                        if job.get("error"):
                            st.error(f"{lab}: {job['error']}")
                            continue
                        done, total = job.get("done", 0), job.get("total", 0)
                        frac = (done / total) if total else 0.0
                        what = ("Loading" if job.get("stage") == "load_db"
                                else "Measuring")
                        st.progress(min(frac, 1.0), text=(
                            f"**{lab}** · {what} {done:,}/{total:,} · {frac:.0%}"
                        ))
            _geometry_progress()

        # --- SMILES progress for raw datasets (background jobs) ---------
        if _smiles_pending:
            @st.fragment(run_every=1.0)
            def _smiles_progress() -> None:
                jobs = _ensure_smiles([lab for lab, _ in picked_series])
                if not jobs:
                    st.rerun(scope="app")  # all done: render the tiles
                with st.container(border=True):
                    st.markdown("**Generating SMILES for functional group / ring plots**")
                    st.caption("Runs in the background; other plots stay usable.")
                    for lab, job in jobs:
                        if job.get("error"):
                            st.error(f"{lab}: {job['error']}")
                            continue
                        f = _job_fraction(job)
                        what = ("Loading" if job.get("stage", "load_db") == "load_db"
                                else "SMILES")
                        st.progress(f, text=(
                            f"**{lab}** · {what} {job.get('done', 0):,}"
                            f"/{job.get('total', 0):,} · {f:.0%}"
                        ))
            _smiles_progress()

        # --- Plot grid: 2 tiles per row ----------------------------------
        if not _tiles:
            st.caption("Enable at least one plot in the sidebar.")
        for _start in range(0, len(_tiles), 2):
            _cols = st.columns(2)
            for _col, render in zip(_cols, _tiles[_start:_start + 2]):
                with _col.container(border=True):
                    render()
