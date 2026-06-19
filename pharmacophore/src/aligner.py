import itertools
import random

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Numerics import rdAlignment

from .features import perceive
from .refine import polish_pose
from .scoring import atom_coords, gaussian_score, pose_clashes

# tuned after profiling imatinib/gefitinib runs
N_CONF_SMALL = 200
N_CONF_LARGE = 500
STALE_LIMIT = 200
MAX_FEATS_PER_SITE = 8
MAX_COMBOS = 800


def n_conformers(target, scale=1):
    n = N_CONF_LARGE if len(target.sites) >= 9 else N_CONF_SMALL
    return n * scale


def has_defined_stereo(mol):
    # Reflecting a conformer mirrors its geometry, which inverts any real
    # stereocenter. Only safe when the SMILES left stereo unspecified.
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            return True
    for bond in mol.GetBonds():
        if bond.GetStereo() != Chem.BondStereo.STEREONONE:
            return True
    return False


def embed(mol, how_many, seed):
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    p.numThreads = 0
    p.useSmallRingTorsions = True
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=how_many, params=p)
    for cid in ids:
        try:
            AllChem.MMFFOptimizeMolecule(mol, confId=cid, maxIters=200)
        except Exception:
            pass
    return list(ids)


def copy_conf(mol, src_id):
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    src = mol.GetConformer(src_id)
    c = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        c.SetAtomPosition(i, src.GetAtomPosition(i))
    m.AddConformer(c, assignId=True)
    return m


def kabsch(ref, probe, wts, flip=False):
    return rdAlignment.GetAlignmentTransform(ref, probe, weights=list(wts), reflect=flip)


def score_pose(mol, sites, tags):
    return gaussian_score(atom_coords(mol, 0, heavy_only=True), sites, tags)


def pools_for_sites(sites, feat_pts):
    out = []
    for site in sites:
        out.append([i for i, fp in enumerate(feat_pts) if fp["family"] == site.family])
    return out


def combo_stream(pools, rng):
    yield greedy_pick_from_pools(pools)

    trimmed = []
    for p in pools:
        if not p:
            trimmed.append([None])
        elif len(p) > MAX_FEATS_PER_SITE:
            trimmed.append(list(rng.sample(p, MAX_FEATS_PER_SITE)))
        else:
            trimmed.append(list(p))

    cap = MAX_COMBOS
    product_size = 1
    for p in trimmed:
        product_size *= max(len(p), 1)
        if product_size > cap:
            break

    if product_size <= cap:
        for combo in itertools.product(*trimmed):
            yield combo
        return

    seen = set()
    tries = 0
    while len(seen) < cap and tries < cap * 3:
        tries += 1
        combo = tuple(rng.choice(p) if p else None for p in trimmed)
        if combo in seen:
            continue
        seen.add(combo)
        yield combo


def greedy_pick_from_pools(pools):
    return tuple(p[0] if p else None for p in pools)


def align_combo(mol, cid, sites, feat_pts, combo, tags, exclusions, reflect_ok=True):
    ref = []
    probe = []
    wts = []
    for site, fi in zip(sites, combo):
        if fi is None:
            continue
        ref.append(list(site.coord))
        probe.append(list(feat_pts[fi]["coord"]))
        wts.append(site.weight)
    if len(ref) < 2:
        return None

    best = None
    for flip in ((False, True) if reflect_ok else (False,)):
        try:
            _, xf = kabsch(ref, probe, wts, flip)
        except Exception:
            continue
        trial = copy_conf(mol, cid)
        AllChem.TransformMol(trial, xf, confId=0)
        if pose_clashes(trial, 0, exclusions):
            continue
        sc = score_pose(trial, sites, tags)
        if best is None or sc > best[0]:
            best = (sc, trial)
    return best


def atom_level_search(mol, cid, target, tags, rng, reflect_ok=True):
    site_pools = []
    for site in target.sites:
        cands = [a for a, fam in tags.items() if site.family in fam]
        if not cands:
            return None
        site_pools.append(rng.sample(cands, min(len(cands), MAX_FEATS_PER_SITE)))

    conf = mol.GetConformer(cid)
    best = None
    for _ in range(500):
        atoms = tuple(rng.choice(p) for p in site_pools)
        ref = [list(s.coord) for s in target.sites]
        probe = []
        for aidx in atoms:
            p = conf.GetAtomPosition(aidx)
            probe.append([p.x, p.y, p.z])
        wts = [s.weight for s in target.sites]

        for flip in ((False, True) if reflect_ok else (False,)):
            try:
                _, xf = kabsch(ref, probe, wts, flip)
            except Exception:
                continue
            trial = copy_conf(mol, cid)
            AllChem.TransformMol(trial, xf, confId=0)
            if pose_clashes(trial, 0, target.excluded):
                continue
            sc = score_pose(trial, target.sites, tags)
            if best is None or sc > best[0]:
                best = (sc, trial)
    return best


def search_conformers(mol, conf_ids, target, rng, reflect_ok=True):
    hits = []
    for cid in conf_ids:
        tags, feat_pts = perceive(mol, cid)
        pools = pools_for_sites(target.sites, feat_pts)
        stale = 0
        best_here = None

        for combo in combo_stream(pools, rng):
            got = align_combo(mol, cid, target.sites, feat_pts, combo, tags, target.excluded, reflect_ok)
            if got is None:
                stale += 1
            else:
                sc, posed = got
                if best_here is None or sc > best_here[0]:
                    best_here = (sc, posed)
                    stale = 0
                else:
                    stale += 1
            if stale >= STALE_LIMIT:
                break

        if best_here is None:
            best_here = atom_level_search(mol, cid, target, tags, rng, reflect_ok)
        if best_here:
            hits.append(best_here)

    hits.sort(key=lambda t: t[0], reverse=True)
    return hits


def find_best_pose(target, seed=0):
    mol = Chem.MolFromSmiles(target.smiles)
    if mol is None:
        raise ValueError("invalid SMILES for %s" % target.name)

    reflect_ok = not has_defined_stereo(mol)
    mol = Chem.AddHs(mol)
    rng = random.Random(seed)
    scale = 1
    hits = []

    for attempt in range(3):
        ids = embed(mol, n_conformers(target, scale), seed + attempt)
        if not ids:
            scale *= 2
            continue
        hits = search_conformers(mol, ids, target, rng, reflect_ok)
        if hits:
            break
        print("warn: %s no clash-free pose, doubling conformers (try %d)" % (target.name, attempt + 1), flush=True)
        scale *= 2

    if not hits:
        raise RuntimeError("gave up on %s" % target.name)

    n_polish = 3 if len(target.sites) >= 9 else 1
    polished = []
    for sc, posed in hits[:n_polish]:
        tags, _ = perceive(posed, 0)
        sc2 = polish_pose(posed, target.sites, target.excluded, tags)
        polished.append((sc2, posed))
    polished.sort(key=lambda t: t[0], reverse=True)

    best_mol = Chem.RemoveHs(polished[0][1])
    tags, _ = perceive(best_mol, 0)
    final_sc = gaussian_score(atom_coords(best_mol, 0, heavy_only=True), target.sites, tags)
    return best_mol, final_sc
