from rdkit import Chem
import torch




#### New implementation ####

bond_dict = [None, Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE,
                 Chem.rdchem.BondType.AROMATIC]


class BasicMolecularMetrics(object):
    def __init__(self, dataset_info, dataset_smiles_list=None):
        self.atom_decoder = dataset_info['atom_decoder']
        self.dataset_smiles_list = dataset_smiles_list
        self.dataset_info = dataset_info

        

    def compute_validity(self, generated):
        """ generated: list of couples (positions, atom_types)"""
        valid = []

        for graph in generated:
            mol = build_molecule(*graph, self.dataset_info)
            smiles = mol2smiles(mol)
            if smiles is not None:
                mol_frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
                largest_mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
                smiles = mol2smiles(largest_mol)
                valid.append(smiles)

        return valid, len(valid) / len(generated)

    def compute_uniqueness(self, valid):
        """ valid: list of SMILES strings."""
        return list(set(valid)), len(set(valid)) / len(valid)

    def compute_novelty(self, unique):
        num_novel = 0
        novel = []
        for smiles in unique:
            if smiles not in self.dataset_smiles_list:
                novel.append(smiles)
                num_novel += 1
        return novel, num_novel / len(unique)

    def _atomic_num(self, atom_idx):
        if 'atomic_nb' in self.dataset_info:
            return self.dataset_info['atomic_nb'][atom_idx]
        return Chem.GetPeriodicTable().GetAtomicNumber(self.atom_decoder[atom_idx])

    def compute_odd_e(self, generated):
        """ generated: list of (positions, atom_types). Returns count of odd-electron molecules. """
        odd = 0
        for _, atom_types in generated:
            total = sum(self._atomic_num(int(a)) for a in atom_types)
            if total % 2 != 0:
                odd += 1
        return odd

    def evaluate(self, generated, check_odd_e=False):
        """ generated: list of pairs (positions: n x 3, atom_types: n [int])
            the positions and atom types should already be masked.
            check_odd_e: if True, also report odd-electron molecule count. """
        stats = {'total': len(generated)}

        if check_odd_e:
            stats['odd_e'] = self.compute_odd_e(generated)
            print(f"Odd-electron molecules: {stats['odd_e']} / {len(generated)}")

        valid, validity = self.compute_validity(generated)
        stats['valid'] = len(valid)
        stats['validity'] = validity
        print(f"Validity over {len(generated)} molecules: {validity * 100 :.2f}%")
        if validity > 0:
            unique, uniqueness = self.compute_uniqueness(valid)
            stats['unique'] = len(unique)
            stats['uniqueness'] = uniqueness
            print(f"duplicates: {len(valid) - len(unique)}")
            print(f"Uniqueness over {len(valid)} valid molecules: {uniqueness * 100 :.2f}%")

            if self.dataset_smiles_list is not None:
                novel , novelty = self.compute_novelty(unique)
                stats['novel'] = len(novel)
                stats['novelty'] = novelty
                print(f"Novelty over {len(unique)} unique valid molecules: {novelty * 100 :.2f}%")

            else:
                novelty = 0.0
                novel = None
        else:
            novelty = 0.0
            uniqueness = 0.0
            unique = None
            novel = None
        return [validity, uniqueness, novelty], unique, novel, stats


def mol2smiles(mol):
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)



def build_molecule(positions, atom_types, dataset_info):
    atom_decoder = dataset_info["atom_decoder"]
    X, A, E = build_xae_molecule(positions, atom_types, dataset_info)
    mol = Chem.RWMol()
    for atom in X.tolist():
        mol.AddAtom(Chem.Atom(atom_decoder[atom]))

    # nonzero() returns bonds in row-major order, same as before.
    for i, j in torch.nonzero(A).tolist():
        mol.AddBond(i, j, bond_dict[int(E[i, j])])
    return mol


# Per-dataset (n_types x n_types x 3) tensor of bond-length thresholds
# (single, double, triple) in pm, margins included. Entry [lo, hi] mirrors
# get_bond_order(decoder[lo], decoder[hi], ...) with lo <= hi, i.e. the
# same sorted-pair lookup the old per-pair loop used. -inf = no such bond.
_THRESHOLD_CACHE: dict = {}


def _bond_thresholds(dataset_info) -> torch.Tensor:
    from bond_analyze import bonds1, bonds2, bonds3, margin1, margin2, margin3

    decoder = tuple(dataset_info["atom_decoder"])
    key = (dataset_info["name"], decoder)
    if key in _THRESHOLD_CACHE:
        return _THRESHOLD_CACHE[key]

    if dataset_info["name"] not in ("qm9", "qm9_second_half", "qm9_first_half", "geom"):
        raise ValueError(f"No bond predictor for dataset {dataset_info['name']!r}")

    neg = float("-inf")
    n = len(decoder)
    t = torch.full((n, n, 3), neg, dtype=torch.float32)
    for lo in range(n):
        for hi in range(lo, n):
            a1, a2 = decoder[lo], decoder[hi]
            if a2 not in bonds1.get(a1, {}):
                continue  # no typical single-bond length -> never bonded
            t1 = bonds1[a1][a2] + margin1
            t2 = bonds2[a1][a2] + margin2 if a2 in bonds2.get(a1, {}) else neg
            t3 = bonds3[a1][a2] + margin3 if a2 in bonds3.get(a1, {}) else neg
            t[lo, hi] = torch.tensor([t1, t2, t3])
            t[hi, lo] = t[lo, hi]  # (i, j) lookups are symmetrised via sorting
    _THRESHOLD_CACHE[key] = t
    return t


def build_xae_molecule(positions, atom_types, dataset_info):
    """ Returns a triplet (X, A, E): atom_types, adjacency matrix, edge_types
        args:
        positions: N x 3  (already masked to keep final number nodes)
        atom_types: N
        returns:
        X: N         (int)
        A: N x N     (bool)                  (binary adjacency matrix)
        E: N x N     (int)  (bond type, 0 if no bond) such that A = E.bool()

    Vectorised equivalent of the old O(N^2) Python loop over
    get_bond_order / geom_predictor: identical float32 distances and
    thresholds, so the resulting bonds are bit-for-bit the same.
    """
    n = positions.shape[0]
    X = atom_types
    thr = _bond_thresholds(dataset_info)

    pos = positions.unsqueeze(0)
    d = 100 * torch.cdist(pos, pos, p=2).squeeze(0)    # pm, float32

    types = atom_types.long()
    pair_thr = thr[types.unsqueeze(1), types.unsqueeze(0)]   # N x N x 3
    single = d < pair_thr[..., 0]
    double = single & (d < pair_thr[..., 1])
    triple = double & (d < pair_thr[..., 2])
    E = single.int() + double.int() + triple.int()

    if dataset_info["name"] == "geom":
        E = (E > 0).int()   # geom_predictor(..., limit_bonds_to_one=True)

    # Old loop only filled the strict lower triangle (j < i): directed graph.
    E = torch.tril(E, diagonal=-1)
    A = E.bool()
    return X, A, E

if __name__ == '__main__':
    smiles_mol = 'C1CCC1'
    print("Smiles mol %s" % smiles_mol)
    chem_mol = Chem.MolFromSmiles(smiles_mol)
    block_mol = Chem.MolToMolBlock(chem_mol)
    print("Block mol:")
    print(block_mol)

