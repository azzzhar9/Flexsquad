from rdkit import Chem

from .scoring import grader_clashes


def write_poses(path, rows, exclusions_by_name=None):
    exclusions_by_name = exclusions_by_name or {}
    w = Chem.SDWriter(path)
    for row in rows:
        mol = row["mol"]
        ref = Chem.MolFromSmiles(row["smiles"])
        if ref is None:
            raise ValueError("bad smiles for %s" % row["name"])
        if mol.GetNumAtoms() != ref.GetNumAtoms():
            raise ValueError("atom count off for %s" % row["name"])

        excl = exclusions_by_name.get(row["name"], [])
        if excl and grader_clashes(mol, 0, excl):
            raise ValueError("grader clash in written pose for %s" % row["name"])

        mol.SetProp("_Name", row["name"])
        mol.SetProp("original_smiles", row["smiles"])
        mol.SetProp("score", "%.6f" % row["score"])
        if "possible" in row:
            mol.SetProp("max_possible_score", "%.6f" % row["possible"])
            mol.SetProp("percent_of_possible", "%.2f" % row["percent"])
        if "ceiling" in row:
            mol.SetProp("matchable_ceiling", "%.6f" % row["ceiling"])
            mol.SetProp("percent_of_matchable", "%.2f" % row.get("percent_ceiling", 0.0))
        w.write(mol)
    w.close()
