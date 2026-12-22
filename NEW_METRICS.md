# New metrics for mol_pipeline

Spec for three new pipeline Steps: `Fingerprint`, `Novelty` and `ComputeGeometry`.
They go into **this repo** (`mol_pipeline`), so the Streamlit dashboard can plot
them and the numbers can be looked at before anything is built on top of them.

Functional group distribution and hydrogen saturation are **not** covered here —
see "Left to do" at the end for where they slot in.

## Why these three

- **Novelty** is currently a stub. `steps/evaluate.py` returns `novel_count = 0`
  and `novelty = 0.0` with a comment saying no reference SMILES set is loaded.
  The CSV has had `Novel` and `Novelty` columns all along with nothing in them.
- **Fingerprints** are needed by `Novelty` for the near-duplicate measure, and
  are the basis of similarity search later.
- **Geometry** is the part every current metric misses. A generated molecule can
  be perfectly valid as a 2D graph and still have bond lengths that are
  physically impossible — and these are 3D generative models, so that is exactly
  what should be measured.

## Conventions this change follows

Nothing new is invented. Each Step:

- lives in `pipelines/steps/<name>.py`
- subclasses `Step` from `steps/base.py`
- declares `name`, `inputs` and `outputs`; the runner wires artifacts by name
  through the per-input `bag` dict
- implements `run(self, ctx, *, <inputs>, **_) -> dict` whose keys match `outputs`
  exactly (`Step.execute` raises if they do not)
- calls `ctx.tick("<stage>", k, n)` inside long loops so the Streamlit progress
  bar keeps moving

## New dependencies

```
posebusters        # geometry validity checks, pip-installable
```

RDKit, torch, ASE and pandas are already in `requirements.txt`.

## Params change

`Params` gains two optional fields.

```python
# pipelines/config.py

@dataclass(frozen=True)
class Reference:
    """Reference set for novelty. `path` is either an ASE .db, or a
    *.smiles.json already produced by a previous pipeline run."""
    path: str
    dataset: str = "qm9"
    tanimoto_threshold: float = 0.9
    max_molecules: int | None = 20000   # subsample for the near-duplicate scan

@dataclass(frozen=True)
class Params:
    filters: FilterFlags
    inputs: tuple[Input, ...]
    output_dir: str
    metrics_csv: str
    artifacts_dir: str
    reference: Reference | None = None      # NEW
    geometry: bool = True                   # NEW — geometry is the slow step
```

Add the matching optional keys to `load_params` and `params.yaml`.

**Reuse an existing output as the reference.** The pipeline already writes
`<name>_raw.smiles.json` for every input. So: run the pipeline once over QM9,
then point `reference.path` at that JSON. No second parse of 130k molecules.

Load it once per run and cache it:

```python
@lru_cache(maxsize=4)
def reference_smiles(path: str, dataset: str) -> frozenset[str]:
    ...   # .smiles.json -> set of canonical SMILES; .db -> parse via LoadDB + Evaluate logic
```

---

## Step 1 — `Fingerprint`

`pipelines/steps/fingerprint.py`

```python
name    = "fingerprint"
inputs  = ("db_smiles",)
outputs = ("fingerprints",)
```

ECFP4 = Morgan radius 2, 2048 bits. Build from the **canonical SMILES**, not from
the 3D molecule: ECFP is a 2D topological fingerprint and the coordinates play no
part in it.

```python
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def _fp(smi: str | None):
    if smi is None:
        return None
    mol = Chem.MolFromSmiles(smi)
    return None if mol is None else _GEN.GetFingerprint(mol)
```

Use `rdFingerprintGenerator`, not `AllChem.GetMorganFingerprintAsBitVect` — the
latter is deprecated and warns on every call.

`fingerprints` is a `list[ExplicitBitVect | None]`, index-aligned with
`db_smiles`. Keep the objects in memory; do not serialise them in this step.

Fans out across cores — see "Parallelism" below.

---

## Step 2 — `Novelty`

`pipelines/steps/novelty.py`

```python
name    = "novelty"
inputs  = ("db_smiles", "is_valid", "is_unique", "fingerprints")
outputs = ("is_novel", "novelty", "novel_count",
           "max_ref_tanimoto", "near_dup_count", "near_dup_fraction")
```

Two measures of the same idea, and the gap between them is the interesting part.

### Strict novelty — exact canonical SMILES match

```python
is_novel[i] = is_valid[i] and db_smiles[i] not in reference_set
novel_count = sum(is_novel)
novelty     = novel_count / unique_count if unique_count else 0.0
```

**Denominator convention:** over unique valid molecules, matching the existing
`uniqueness = unique_count / valid_count`. MOSES and GuacaMol do the same. Write
it in the docstring, because the convention varies between papers and the number
is meaningless without it.

### Near-duplicate — Tanimoto above a threshold

A molecule one methyl group from a training example is a different SMILES string,
so strict novelty calls it novel. Its fingerprint barely changes, so Tanimoto
calls it a near-duplicate. Reporting both exposes a model that is memorising
scaffolds and decorating them.

```python
from rdkit import DataStructs

sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)   # C++, one call per molecule
max_ref_tanimoto[i] = max(sims)
near_dup = max_ref_tanimoto[i] >= ctx.params.reference.tanimoto_threshold
```

Record `max_ref_tanimoto` as a continuous value, not just the boolean. That lets
the threshold be varied afterwards — 0.8, 0.85, 0.9, 0.95 — producing a curve
rather than one number that depends on where the line was drawn.

**This is the expensive part.** 5,000 generated against 130,000 reference is 650
million comparisons. Hence `max_molecules` in `Reference`: subsample the reference
with a fixed seed by default, and record in the output that it was subsampled, so
nobody reads the number as exact. The full version belongs in Postgres later,
where a GiST index on the fingerprint column makes a threshold query fast.

### When no reference is configured

Return zeros for every field. This matters: the CSV columns then come out exactly
as they do today, so `baselines/molecular_metrics.baseline_*.csv` still match and
the parity gate keeps passing.

### One change to `evaluate.py`

Remove `novelty`, `novel_count` from `Evaluate`'s `outputs` tuple and from its
return dict, along with the placeholder comment. `Novelty` owns them now. Leave
everything else in that step alone — its uniqueness semantics are what the
baselines were captured against.

---

## Step 3 — `ComputeGeometry`

`pipelines/steps/compute_geometry.py`

```python
name    = "compute_geometry"
inputs  = ("molecules",)
outputs = ("pb_results", "bond_rows", "planarity", "strain_energy", "geometry_summary")
```

This step has two halves, and the split is deliberate.

### Half one: PoseBusters, for the standard pass/fail gate

**Do not hand-roll the geometry checks.** PoseBusters already does them, it is
the tool the 3D generative modelling field has settled on, and it is citable.
Papers in this area now routinely report PoseBusters pass rates alongside
validity, so using it makes your numbers directly comparable to published ones.

```python
from posebusters import PoseBusters

buster = PoseBusters(config="mol")     # standalone molecule, no receptor
df = buster.bust([mol, ...])           # one row per molecule, one column per check
```

Three configs ship with it: `redock`, `dock` and `mol`. **`mol` is the one you
want** — a generated molecule with no protein, which is exactly the de novo case.
On the command line the same thing is `bust molecule_pred.sdf`.

The checks in `mol` mode cover molecule loading, sanitisation, InChI
convertibility, bond lengths, bond angles, internal steric clash, aromatic ring
flatness, double-bond flatness, and an internal energy ratio. The receptor checks
(distance to protein, volume overlap) drop out when there is no protein.

Confirm the exact column list by running it once on ten molecules and printing
`df.columns` — build the schema from what it actually returns rather than from
this document.

### Half two: raw measurements, for distributions

PoseBusters answers "did this molecule pass". It does not tell you *by how much*
a bond was wrong, which model drifts furthest, or which substructures fail. For
that you need the continuous values, so measure them yourself as well:

```python
X, A, E = build_xae_molecule(positions, atom_types, info)
d = 100 * torch.cdist(positions.unsqueeze(0), positions.unsqueeze(0)).squeeze(0)
for i, j in torch.nonzero(A).tolist():
    order  = int(E[i, j])                    # 1, 2 or 3
    a, b   = decoder[int(X[i])], decoder[int(X[j])]
    length = float(d[i, j])                  # picometres
```

`build_xae_molecule` in `rdkit_functions.py` already returns atom types,
adjacency and bond orders, vectorised, with distances in **picometres**
(`d = 100 * torch.cdist(...)`). `E` is lower triangular, so each bond appears
exactly once. These are bit-for-bit the same bonds `build_molecule` used — do not
re-derive them.

Reference lengths are already in the repo, in `bond_analyze.py`: `bonds1`,
`bonds2`, `bonds3` in pm, with `margin1, margin2, margin3 = 10, 5, 3`. Today they
are only used forwards, to guess bond order from distance. Run them backwards:

```python
ref       = (bonds1, bonds2, bonds3)[order - 1][a][b]
deviation = length - ref                      # pm, signed
```

Emit one row per bond:

```python
{"mol_index": k, "bond_key": f"{a}-{b} {order}", "length_pm": length,
 "deviation_pm": deviation}
```

The better normaliser comes free once a reference run is in the database: compute
the mean and standard deviation of each `bond_key` across the reference set and
express deviation in those units. That is a real z-score, unlike dividing by the
perception margin. Leave a `z_score` column for it.

Also record, per molecule:

- **worst ring planarity**, in ångströms — fit a plane through each aromatic
  ring's atoms by SVD, take the maximum absolute distance, keep the worst ring
- **strain energy**, in kcal/mol — MMFF94 energy before minimisation minus after

Both are continuous where PoseBusters gives pass/fail, which is the point of
computing them separately.

### Building a molecule with coordinates

PoseBusters, planarity and strain all need an RDKit `Mol` **with a conformer**,
and `build_molecule` does not attach one — it only builds topology. Add it:

```python
from rdkit.Geometry import Point3D

mol  = build_molecule(positions, atom_types, info)
conf = Chem.Conformer(mol.GetNumAtoms())
for idx, p in enumerate(positions.tolist()):
    conf.SetAtomPosition(idx, Point3D(*p))
mol.AddConformer(conf)
```

Sanitise inside `try/except` — invalid molecules are expected. Record `None` for
every geometry field and move on; do not let one bad molecule kill the run.

The datasets are loaded with `remove_h=False`, so hydrogens are already explicit.
Do not call `AddHs`.

### Strain energy details

```python
from rdkit.Chem import AllChem

props = AllChem.MMFFGetMoleculeProperties(mol)
ff    = AllChem.MMFFGetMoleculeForceField(mol, props)
e0    = ff.CalcEnergy()
ff.Minimize(maxIts=500)
strain = e0 - ff.CalcEnergy()
```

MMFF94 cannot parameterise every structure. Fall back to UFF
(`AllChem.UFFGetMoleculeForceField`), and record `None` if that fails too.

**Validate before relying on it.** Run it over a few hundred molecules first and
check the failure rate and the spread. If MMFF fails on a large fraction of
generated structures, it is not a headline metric. PoseBusters' own energy-ratio
check is the fallback, since it is already validated.

### Cost warning

PoseBusters' internal energy check generates roughly 50 conformers per molecule
to compute its ratio. That is by far the most expensive thing in the pipeline.
Measure it on a hundred molecules before running ten thousand, and consider
turning that one check off for large runs if the ratio adds nothing over the raw
strain energy you are computing anyway.

---

## Parallelism

`Fingerprint` and `ComputeGeometry` fan out across cores with a
`multiprocessing.Pool`. Every molecule is independent, so this is free.

Keep the per-molecule function at module level so it is picklable, and pass
`(positions, atom_types)` tuples rather than RDKit objects — `Mol` objects are
expensive to pickle and some carry state that does not survive the trip.

`Novelty` does **not** fan out: it needs the whole set to compare against the
reference. Neither do the existing steps — `Evaluate`'s uniqueness logic needs
every molecule at once, and the rest are fast enough.

Profile before optimising anything else. `LoadDB` is a candidate because
`build_xae_molecule` runs per molecule, but measure first.

---

## Runner wiring

In `_run_pair`, after the `Evaluate` call and before `WriteJSONs("raw", ...)`:

```python
bag.update(Fingerprint().execute(ctx, db_smiles=bag["db_smiles"]))

bag.update(Novelty().execute(
    ctx,
    db_smiles=bag["db_smiles"], is_valid=bag["is_valid"],
    is_unique=bag["is_unique"], fingerprints=bag["fingerprints"],
))

if ctx.params.geometry:
    bag.update(ComputeGeometry().execute(ctx, molecules=bag["molecules"]))
```

`WriteMetrics` already takes `novel_count` and `novelty` from the bag, so it needs
no change at all — it just starts receiving real numbers.

Update the docstring at the top of `runner.py`, which lists the step order.

## Outputs — and the parity gate

`steps/write_metrics.py` says the columns must match the old `filter.py` exactly,
because `baselines/molecular_metrics.baseline_*.csv` are diffed against them.

**Do not add geometry columns to `metrics.csv`.** Write separate artifacts
instead, following the `WriteJSONs` pattern and the naming rules in `catalog.py`:

- `<name>_geometry.json` — per-molecule PoseBusters pass/fail columns, planarity,
  strain energy, plus the run-level summary and pass rates
- `<name>_bonds.json` — the bond rows, or CSV if they get large

That leaves `metrics.csv` byte-identical when no reference is configured, so the
parity gate keeps working. Once novelty is switched on the CSV legitimately
changes, and the baselines get regenerated — but that is a deliberate, separate
commit.

## Dashboard

Add plot modules to `plots/` and register them in `plots/registry.py`. Keep them
free of Streamlit imports, as the existing ones are. Four worth having:

1. PoseBusters pass rate per check, as a grouped bar across uploaded databases —
   this is the chart that matches published tables
2. Bond length deviation, histogram per `bond_key`, generated run against reference
3. Ring planarity distribution, one curve per database
4. Strain energy distribution, with the median called out

The dashboard reads the new JSONs the same way it reads `*.ecomp.json` today, so
comparing raw databases stays instant.

## Tests

Use molecules with known answers rather than generated ones:

- **Benzene from an ideal geometry** — passes every PoseBusters check, planarity
  near 0, strain near 0, bond deviations near 0
- **Benzene with one atom displaced 0.3 Å out of plane** — the flatness check
  should fail and planarity should report roughly 0.3
- **Ethane with the C-C bond stretched to 180 pm** — the bond length check should
  fail, deviation about +26 pm
- **A molecule MMFF cannot parameterise** — asserts the UFF fallback and the
  `None` path
- **Novelty with a reference set containing the input** — novelty 0; with a
  disjoint set — novelty 1

Add a parity test asserting that with `reference=None` the metrics CSV still
matches the baselines.

Mock or skip PoseBusters in unit tests if it is slow; keep one integration test
that actually runs it on a handful of molecules.

## Left to do

Functional group distribution and hydrogen saturation. They fit the same shape as
the three above — a `ComputeDescriptors` step taking `db_smiles`, emitting a
per-molecule dict, written to a new JSON and plotted. Saturation is
`Descriptors.FractionCSP3`; functional groups are either `rdkit.Chem.Fragments`
or a SMARTS dictionary, which has the advantage that you choose which groups matter.

Both belong in this repo for the same reason as the rest: the Streamlit app should
be able to plot them.