"""
molecular core classification: 
RDKit + NetworkX for heavy lifting
pandas only for bin_cores.

concept: heavy-atom 2-core plus ONE neighbour shell on its non-ring atoms defines the molecualr core
The core identity preserves elements, charges, aromaticity and bond orders, meaning:

R-Ph-COO-Ph-R'    != R-Ph-COS-Ph-R'      <-- ester vs thioester, different core
R-Ph-COO-Ph(F)-R  == R-Ph(F)-COO-Ph-R'   <-- same core, different fluorination pattern

it ignores stereochemistry, isotope labels and atom-map labels, but that culd be added.

"""

"""
general workflow idea:

1) read molecules as smiles
2) identify core from graph + tricks
3) read over many many molecules
4) bin them into different core groups
5) do some other analysis
...
n) done
"""

from hashlib import sha256 # for verifying 

import networkx as nx
from rdkit import Chem


def mol_to_graph(mol):
    """
    Get a labelled heavy-atom graph; node IDs are atom indices in `mol`.
    """
    graph = nx.Graph()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            graph.add_node(
                atom.GetIdx(),
                element=atom.GetSymbol(),
                atomic_number=atom.GetAtomicNum(),
                formal_charge=atom.GetFormalCharge(),
                aromatic=atom.GetIsAromatic(),
                in_ring=atom.IsInRing(),
            )
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in graph and b in graph:
            graph.add_edge(a, b, bond_order=bond.GetBondTypeAsDouble(),
                           aromatic=bond.GetIsAromatic())
    return graph


def smiles_to_graph(smiles):
    """
    full workflow of smiles >> a molecular graph.
    
    parses one whole molecule. returns an rdkit mol object and the networkx graph.

    note:
    it will reject invalid or empty (i.e. None, flag A) SMILES, wildcard atoms (flag B)
    it will reject SMILES with more than one molecule (i.e. not connected, flag C))
    atom indices refer to this returned mol, not the re-parsed canonical SMILES.
    """
    
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Missing SMILES")
        
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    mol = Chem.MolFromSmiles(smiles.strip(), params)
    
    if mol is None or mol.GetNumAtoms() == 0: #flag A
        raise ValueError("Invalid SMILES")
        
    if len(Chem.GetMolFrags(mol)) != 1: #flag B
        raise ValueError("Disconnected SMILES: supply one molecule per row")
         
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()): #flag C
        raise ValueError("Wildcard atoms are not supported")
        
    return mol, mol_to_graph(mol)


def get_chemical_core(mol, graph=None):
    """
    input:  mol- rdkit mol object. graph = a mol graph. If not given, it'll create it from the passed mol object
    returns: backbone_atom_set, chemical_core_atom_set

    hydrogens are explicitly excluded (ghence, heavy-atom)
    
    expansion (i.e. completion of linkers) is one shell only, and only from NON-RING backbone atoms...
    ... this way it doesn't capture things like lateral groups etc. Of course if the lateral group is a...
    ... ring, or contains a ring, then it'll capture it as part of the core.
    
    **All rings, including cyclic side groups, remain in the backbone**
    
    """
    if graph is None:
        graph = mol_to_graph(mol)
        
    backbone = set(nx.k_core(graph, k=2).nodes())
    core = set(backbone)
    
    for idx in backbone:
        atom = mol.GetAtomWithIdx(idx)
        if not atom.IsInRing():
            core.update(n.GetIdx() for n in atom.GetNeighbors()
                        if n.GetAtomicNum() > 1)
            
    return backbone, core


def core_to_key(mol, core_atoms):
    """
    this is the cannonical graph-SMILES key, its independent of atom order and hydrogens.

    we rebuild only the retained labelled graph; disable implicit hydrogens.
    important - DON'T add hydrogens, turns out that can alter retained aromaticity...
    
    the bracketed key describes a graph, not an isolated chemical compound
    the input molecule is not (and must not be) modified
    
    """
    
    if not core_atoms:
        raise ValueError("No cyclic core (empty graph-theoretic 2-core)")
        
    edited = Chem.RWMol()
    mapping = {}
    
    for idx in sorted(core_atoms):
        original = mol.GetAtomWithIdx(idx)
        atom = Chem.Atom(original.GetAtomicNum())
        atom.SetFormalCharge(original.GetFormalCharge())
        atom.SetIsAromatic(original.GetIsAromatic())
        atom.SetNoImplicit(True)
        mapping[idx] = edited.AddAtom(atom)
        
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        
        if a in mapping and b in mapping:
            edited.AddBond(mapping[a], mapping[b], bond.GetBondType())
            edited.GetBondBetweenAtoms(mapping[a], mapping[b]).SetIsAromatic(
                bond.GetIsAromatic())
            
    core_mol = edited.GetMol()
    core_mol.UpdatePropertyCache(strict=False)
    
    return Chem.MolToSmiles(core_mol, canonical=True, isomericSmiles=False)


def classify_smiles(smiles):
    """
    classify one molecule into a core-type; return plain, JSON-like metadata.

    core_key is the authoritative bin key. core_id is its SHA-256 digest,
    prefixed with 'core_'; it is independent of dataset order/population.

    In the MMPA draft paper, RM734 is C001 and so on. This is not forced, it is just sorted
    based on how populated they are (in the bin_cores function).
    """
    
    mol, graph = smiles_to_graph(smiles)
    backbone, core = get_chemical_core(mol, graph)
    key = core_to_key(mol, core)
    unlabelled = Chem.Mol(mol)
    
    for atom in unlabelled.GetAtoms():
        atom.SetAtomMapNum(0)
        
    return {
        "canonical_smiles": Chem.MolToSmiles(unlabelled, canonical=True),
        "core_id": "core_" + sha256(key.encode("utf-8")).hexdigest(),
        "core_key": key,
        "backbone_atoms": sorted(backbone),
        "core_atoms": sorted(core),
    }


def bin_cores(data, smiles_col="SMILES"):
    """
    returne (assigned_rows, core_summary) without changing the input.

    we preserve the original row/column/index. 
    
    If we have a bad row(s) - typically they have blank core  metadata and/or a core_error message
    then these are excluded from the summary.
    
    n_molecules counts unique canonical full-molecule SMILES (including stereochemistry; but we could
    turn that of if we wanted).

    !!!
    no phase filtering, deduplication, or transition parsing is performed!
    if you need to deduplicate, do it elsewhere.
    if you need to check for errors, typos etc, conflicting reports.... do it elsewhere.
    !!!
    
    Note that the latest nf_list.csv I have has been fairly heavily checked, not saying
    its perfect but its probably not bad. The biggest sticking point in the data is cases where
    the same molecule is reported twice, with different reported properties.
    """
    
    fields = ["canonical_smiles", "core_id", "core_key",
              "backbone_atoms", "core_atoms", "core_error"]
    
    if smiles_col not in data.columns:
        raise KeyError(f"Missing SMILES column: {smiles_col!r}")
        
    overlap = set(fields).intersection(data.columns)
    
    if overlap:
        raise ValueError(f"Output columns already exist: {sorted(overlap)}")
        
    records = []
    
    for smiles in data[smiles_col]:
        try:
            record = classify_smiles(smiles)
            record["core_error"] = ""
            
        except ValueError as exc:
            record = dict.fromkeys(fields)
            record["core_error"] = str(exc)
            
        records.append(record)
    assigned = data.copy()
    
    for field in fields:
        assigned[field] = [record[field] for record in records]
        
    valid = assigned.loc[assigned["core_error"].eq("")]
    
    summary = (
        valid.groupby(["core_id", "core_key"], sort=False)
        .agg(n_rows=("canonical_smiles", "size"),
             n_molecules=("canonical_smiles", "nunique"))
        .reset_index()
        .sort_values(["n_molecules", "n_rows", "core_key"],
                     ascending=[False, False, True])
        .reset_index(drop=True)
    )
    
    return assigned, summary
