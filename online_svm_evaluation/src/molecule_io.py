from rdkit import Chem
from rdkit.Chem import ForwardSDMolSupplier
from rdkit.Chem import AllChem


def read_sdf(file_handle):
    """Generator to read molecules from SDF.

    """
    with Chem.ForwardSDMolSupplier(file_handle) as fsuppl:
        for mol in fsuppl:
            yield mol


def count_entries_sdf(file_handle) -> int:
    file_string = file_handle.read()
    mol_string_entries = file_string.split('$$$$\n')
    if len(mol_string_entries) == 0:
        return 0
    if len(mol_string_entries[-1].strip()) == 0:
        return len(mol_string_entries) - 1
    return len(mol_string_entries)