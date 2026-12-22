"""ComputeGeometry: is the 3D structure physically plausible?

Every other metric in this pipeline reads the molecule as a 2D graph. A
generated molecule can be perfectly valid there and still have bonds no
chemist would accept — and these are 3D generative models, so that is
exactly the thing worth measuring.

Two halves, deliberately separate:

**PoseBusters** gives the standard pass/fail gate, in `mol` mode (a
molecule with no receptor, the de novo case). It is what the field
reports, so these numbers are comparable with published tables.

**Raw measurements** give the distributions PoseBusters cannot: by how
much a bond was wrong, which bond types drift, how far out of plane a
ring sits, how strained the conformer is. Pass rates say a run is bad;
these say how and by how much.

The energy check
----------------
PoseBusters' `internal_energy` check generates 50 conformers per
molecule to compute its ratio. Measured on 200 real EDM/QM9 molecules
(10-core Mac):

    full mol config        161 ms/mol    53.6 min per 20,000
    without energy_ratio    10 ms/mol     3.3 min per 20,000

94% of the cost for one boolean, which passed on 100% of that sample
while the raw strain energy computed here covers the same ground
continuously. It is therefore off by default; set
`geometry_energy_check: true` in params.yaml to include it.

What bond deviations can and cannot show
----------------------------------------
Bonds come from `build_xae_molecule`, which decides them by comparing
distances against the same tables the deviations are measured from. A
bond longer than the reference plus its margin is therefore not a
stretched bond: it is no bond at all. Deviations are bounded by
margin1/2/3 = 10/5/3 pm, and a badly stretched bond leaves the rows
entirely, showing up as a fragmented molecule in PoseBusters'
`all_atoms_connected` instead. The two halves of this step cover each
other; neither is sufficient alone.
"""

from __future__ import annotations

import inspect
import multiprocessing
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from rdkit_functions import build_molecule, build_xae_molecule

from ..context import RunContext
from ..workers import pool_size
from ..datasets import info_for
from .base import Step

# Molecules per pool task. PoseBusters is batched, so chunks are the
# unit of work rather than single molecules.
CHUNK = 250
# Below this, a pool costs more than it saves (see fingerprint.py; the
# per-molecule cost here is ~100x higher, so the threshold is lower).
POOL_THRESHOLD = 500

# A geometry worker holds torch, RDKit and PoseBusters plus a chunk of
# molecules. Measured RSS sits near 500 MB; the figure only has to be
# the right order of magnitude to stop a small container from being
# asked for more workers than it can hold.
WORKER_MB = 600

PERCENTILES = (5, 25, 50, 75, 95)


# ---------------------------------------------------------------------------
# PoseBusters configuration
# ---------------------------------------------------------------------------
def pb_config(energy_check: bool) -> dict:
    """The shipped `mol` config, optionally minus the energy modules."""
    import posebusters

    path = Path(inspect.getfile(posebusters)).parent / "config" / "mol.yml"
    cfg = yaml.safe_load(path.read_text())
    if not energy_check:
        cfg = {**cfg, "modules": [m for m in cfg["modules"]
                                  if m["function"] != "energy_ratio"]}
    return cfg


# ---------------------------------------------------------------------------
# Per-molecule measurements
# ---------------------------------------------------------------------------
def mol_with_conformer(positions, atom_types, info):
    """build_molecule builds topology only; geometry needs coordinates."""
    mol = build_molecule(positions, atom_types, info)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for idx, p in enumerate(positions.tolist()):
        conf.SetAtomPosition(idx, Point3D(*p))
    mol.AddConformer(conf)
    return mol


def worst_ring_planarity(mol) -> float | None:
    """Largest distance (A) of any aromatic-ring atom from the best-fit
    plane through its ring, over all aromatic rings. None when the
    molecule has none.

    The plane is fitted by SVD: the smallest singular vector of the
    centred coordinates is the plane normal, so the distances are the
    projections onto it.
    """
    try:
        conf = mol.GetConformer()
    except ValueError:
        return None
    worst = None
    for ring in mol.GetRingInfo().AtomRings():
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        pts = np.array([list(conf.GetAtomPosition(i)) for i in ring])
        centred = pts - pts.mean(axis=0)
        normal = np.linalg.svd(centred)[2][-1]
        d = float(np.abs(centred @ normal).max())
        worst = d if worst is None else max(worst, d)
    return worst


def strain_energy(mol) -> float | None:
    """MMFF94 energy before minimisation minus after, in kcal/mol.

    Falls back to UFF where MMFF has no parameters, and to None where
    neither can handle the structure.
    """
    for kind in ("mmff", "uff"):
        try:
            # `work` must stay referenced for as long as `ff` is used: an
            # RDKit force field points at the molecule it was built from,
            # and letting the copy be collected segfaults the interpreter.
            # (Minimize moves atoms, hence the copy rather than `mol`.)
            work = Chem.Mol(mol)
            if kind == "mmff":
                props = AllChem.MMFFGetMoleculeProperties(work)
                ff = (None if props is None
                      else AllChem.MMFFGetMoleculeForceField(work, props))
            else:
                ff = AllChem.UFFGetMoleculeForceField(work)
            if ff is None:
                continue
            before = ff.CalcEnergy()
            ff.Minimize(maxIts=500)
            after = ff.CalcEnergy()
            del ff          # drop the field before `work` goes out of scope
            return float(before - after)
        except Exception:
            continue
    return None


def _ref_length(decoder, t_i: int, t_j: int, order: int) -> float | None:
    """Typical length (pm) for this bond, from bond_analyze.

    Mirrors _bond_thresholds in rdkit_functions: the tables are keyed by
    the lower *decoder index* first, not alphabetically, so the lookup
    has to be ordered the same way or it silently misses.
    """
    from bond_analyze import bonds1, bonds2, bonds3

    lo, hi = sorted((int(t_i), int(t_j)))
    a, b = decoder[lo], decoder[hi]
    table = (bonds1, bonds2, bonds3)[order - 1]
    value = table.get(a, {}).get(b)
    return float(value) if value else None


def bond_rows(positions, atom_types, info, mol_index: int) -> list[dict]:
    """One row per bond: measured length and signed deviation, in pm.

    Reuses build_xae_molecule, so these are bit-for-bit the bonds
    build_molecule used. E is strict lower triangular, so each bond
    appears exactly once.
    """
    decoder = info["atom_decoder"]
    X, A, E = build_xae_molecule(positions, atom_types, info)
    pos = positions.unsqueeze(0)
    d = 100 * torch.cdist(pos, pos, p=2).squeeze(0)   # pm, as in bond_analyze

    rows = []
    for i, j in torch.nonzero(A).tolist():
        order = int(E[i, j])
        a, b = decoder[int(X[i])], decoder[int(X[j])]
        length = float(d[i, j])
        ref = _ref_length(decoder, int(X[i]), int(X[j]), order)
        rows.append({
            "mol_index": mol_index,
            # Sorted so C-O and O-C land in the same bucket.
            "bond_key": f"{'-'.join(sorted((a, b)))} {order}",
            "length_pm": length,
            "deviation_pm": None if ref is None else length - ref,
            "z_score": None,   # filled once a reference run supplies per-key
                               # mean/stdev; see NEW_METRICS.md
        })
    return rows


def to_payload(molecules):
    """torch tensors -> numpy, for sending to a pool worker.

    Pickling a torch tensor does not copy its bytes: torch's reducer
    moves the storage into a shared-memory segment and sends a handle.
    One segment per tensor, two tensors per molecule, so a 20,000
    molecule set asks /dev/shm for 40,000 segments. Docker gives a
    container 64 MB of /dev/shm by default, and the run dies with

        RuntimeError: unable to write to file </torch_117_...>:
        No space left on device (28)

    macOS does not share tensors this way, which is why this only ever
    appeared once deployed. Plain Python lists pickle as bytes and touch
    no shared memory, so convert at the boundary and convert back inside
    the worker. Lists rather than numpy arrays because `tensor.numpy()`
    raises when torch and numpy are built against different major
    versions, which is true of at least one environment this runs in.
    Molecules here are tens of atoms, so the conversion is cheap.
    """
    return [(p.tolist(), a.tolist()) for p, a in molecules]


def from_payload(payload):
    """lists -> torch, inside the worker. build_molecule and
    build_xae_molecule both want tensors, with the same dtypes LoadDB
    produced: float32 coordinates, int64 atom types."""
    return [
        (torch.tensor(p, dtype=torch.float32), torch.tensor(a, dtype=torch.long))
        for p, a in payload
    ]


def geometry_for_chunk(task) -> list[dict]:
    """Measure one chunk of molecules. Module level so a pool can pickle it.

    task = (dataset, start_index, [(positions, atom_types), ...]) with
    the arrays as plain lists — see to_payload for why not tensors.
    Returns one dict per molecule, in the order given.
    """
    dataset, start, payload = task
    molecules = from_payload(payload)
    info = info_for(dataset)

    out = []
    mols = []
    for k, (positions, atom_types) in enumerate(molecules):
        idx = start + k
        record: dict[str, Any] = {
            "planarity": None, "strain_energy": None, "bonds": [], "pb": None,
        }
        try:
            mol = mol_with_conformer(positions, atom_types, info)
            record["bonds"] = bond_rows(positions, atom_types, info, idx)
            # Planarity and strain need a sanitised molecule; ~15% of a
            # generated set fails, which is normal. Record None, continue.
            sanitised = Chem.Mol(mol)
            try:
                Chem.SanitizeMol(sanitised)
            except Exception:
                sanitised = None
            if sanitised is not None:
                record["planarity"] = worst_ring_planarity(sanitised)
                record["strain_energy"] = strain_energy(sanitised)
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
            mol = None
        mols.append(mol)
        out.append(record)

    # PoseBusters, batched over the chunk.
    from posebusters import PoseBusters

    runnable = [(k, m) for k, m in enumerate(mols) if m is not None]
    if runnable:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = PoseBusters(config=_CHUNK_PB_CONFIG).bust([m for _, m in runnable])
        records = df.to_dict("records")
        for (k, _), row in zip(runnable, records):
            out[k]["pb"] = {str(c): (None if v is None else bool(v))
                            for c, v in row.items()}
    return out


# Set per process: the config is identical for every chunk, and passing
# it in every task would pickle the whole YAML tree each time.
_CHUNK_PB_CONFIG: dict = {}


def _init_worker(config: dict) -> None:
    global _CHUNK_PB_CONFIG
    _CHUNK_PB_CONFIG = config
    import torch as _torch
    _torch.set_num_threads(1)   # several workers x several threads = thrash


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarise(values) -> dict:
    """Mean plus p5/p25/p50/p75/p95 of a continuous quantity.

    A mean alone hides a bimodal distribution — most bonds fine, a tail
    badly stretched, mean looks healthy — which is the shape that
    matters most for generated structures.
    """
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0, "mean": None,
                **{f"p{p}": None for p in PERCENTILES}}
    arr = np.asarray(vals, dtype=float)
    qs = np.percentile(arr, PERCENTILES)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        **{f"p{p}": float(q) for p, q in zip(PERCENTILES, qs)},
    }


def build_summary(pb_results, planarity, strain, rows, energy_check) -> dict:
    checks = sorted({c for r in pb_results if r for c in r})
    pass_rates = {}
    for c in checks:
        seen = [r[c] for r in pb_results if r and r.get(c) is not None]
        pass_rates[c] = (sum(seen) / len(seen)) if seen else None

    scored = [r for r in pb_results if r]
    all_pass = [all(v for v in r.values() if v is not None) for r in scored]

    by_key: dict[str, list] = {}
    for row in rows:
        if row["deviation_pm"] is not None:
            by_key.setdefault(row["bond_key"], []).append(row["deviation_pm"])

    return {
        "n_molecules": len(planarity),
        "n_posebusters_scored": len(scored),
        "energy_check": energy_check,
        "posebusters_pass_rates": pass_rates,
        "posebusters_all_pass_rate": (sum(all_pass) / len(all_pass)) if all_pass else None,
        "planarity_angstrom": summarise(planarity),
        "strain_energy_kcal_per_mol": summarise(strain),
        "bond_deviation_pm": summarise([r["deviation_pm"] for r in rows]),
        "bond_abs_deviation_pm": summarise(
            [abs(r["deviation_pm"]) for r in rows if r["deviation_pm"] is not None]),
        "bond_deviation_pm_by_key": {
            k: summarise(v) for k, v in sorted(by_key.items())},
    }


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------
class ComputeGeometry(Step):
    name = "compute_geometry"
    inputs = ("molecules",)
    outputs = ("pb_results", "bond_rows", "planarity", "strain_energy",
               "geometry_summary")

    def run(self, ctx: RunContext, *, molecules, **_: Any) -> dict[str, Any]:
        n = len(molecules)
        energy_check = getattr(ctx.params, "geometry_energy_check", False)
        config = pb_config(energy_check)
        tasks = [
            (ctx.input.dataset, start,
             to_payload(molecules[start:start + CHUNK]))
            for start in range(0, n, CHUNK)
        ]

        results: list[dict] = []
        # Not Pool() with no argument: that asks os.cpu_count(), which
        # reports the host's cores inside a container and oversubscribes
        # a small instance until the parent cannot start a thread.
        n_workers = pool_size(WORKER_MB, n_tasks=len(tasks))
        if n >= POOL_THRESHOLD and n_workers > 1:
            mp = multiprocessing.get_context("spawn")
            with mp.Pool(n_workers, initializer=_init_worker,
                         initargs=(config,)) as pool:
                for chunk in pool.imap(geometry_for_chunk, tasks):
                    results.extend(chunk)
                    ctx.tick("compute_geometry", len(results), n)
        else:
            _init_worker(config)
            for task in tasks:
                results.extend(geometry_for_chunk(task))
                ctx.tick("compute_geometry", len(results), n)

        pb_results = [r["pb"] for r in results]
        planarity = [r["planarity"] for r in results]
        strain = [r["strain_energy"] for r in results]
        rows = [row for r in results for row in r["bonds"]]
        summary = build_summary(pb_results, planarity, strain, rows, energy_check)

        rate = summary["posebusters_all_pass_rate"]
        if rate is not None:
            print(f"PoseBusters: {rate * 100:.2f}% of {summary['n_posebusters_scored']}"
                  f" molecules pass every check")
        return {
            "pb_results": pb_results,
            "bond_rows": rows,
            "planarity": planarity,
            "strain_energy": strain,
            "geometry_summary": summary,
        }
