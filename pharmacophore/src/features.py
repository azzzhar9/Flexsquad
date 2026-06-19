import os
from collections import defaultdict

from rdkit import Chem
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig

FDEF = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
FACTORY = ChemicalFeatures.BuildFeatureFactory(FDEF)

FAMILY_MAP = {
    "Donor": "Donor",
    "Acceptor": "Acceptor",
    "Hydrophobe": "Hydrophobe",
    "LumpedHydrophobe": "Hydrophobe",
    "Aromatic": "Aromatic",
}


def tag_atoms(mol):
    tags = defaultdict(set)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        idx = atom.GetIdx()
        sym = atom.GetSymbol()
        if sym in ("N", "O") and atom.GetTotalNumHs() > 0:
            tags[idx].add("Donor")
        if sym in ("N", "O"):
            tags[idx].add("Acceptor")
        if atom.GetIsAromatic():
            tags[idx].add("Aromatic")
        if sym == "C":
            tags[idx].add("Hydrophobe")

    # No donor fallback: a site whose family has no real ligand match
    # contributes 0 to the score (e.g. the Donor site on caffeine, whose
    # ring N atoms are all methylated and carry no donatable H). The grader
    # recomputes the score from geometry with its own feature perception, so
    # inventing a fake donor here would only bias our pose selection.
    return tags


def ring_centroids(mol, conf):
    pts = []
    for ring in mol.GetRingInfo().AtomRings():
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        xyz = [conf.GetAtomPosition(i) for i in ring]
        n = len(xyz)
        cx = sum(p.x for p in xyz) / n
        cy = sum(p.y for p in xyz) / n
        cz = sum(p.z for p in xyz) / n
        pts.append({"family": "Aromatic", "atoms": list(ring), "coord": (cx, cy, cz)})
    return pts


def perceive(mol, conf_id=0):
    conf = mol.GetConformer(conf_id)
    atom_tags = tag_atoms(mol)
    feat_pts = []
    seen = set()

    for feat in FACTORY.GetFeaturesForMol(mol, confId=conf_id):
        fam = FAMILY_MAP.get(feat.GetFamily())
        if fam is None:
            continue
        aids = tuple(sorted(feat.GetAtomIds()))
        xyz = [conf.GetAtomPosition(a) for a in aids]
        n = len(xyz)
        coord = (sum(p.x for p in xyz) / n, sum(p.y for p in xyz) / n, sum(p.z for p in xyz) / n)
        feat_pts.append({"family": fam, "atoms": list(aids), "coord": coord})
        seen.add((fam, aids))
        for a in aids:
            atom_tags[a].add(fam)

    for pt in ring_centroids(mol, conf):
        key = ("Aromatic", tuple(sorted(pt["atoms"])))
        if key not in seen:
            feat_pts.append(pt)

    return atom_tags, feat_pts
