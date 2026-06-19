import math

GAUSS_SIGMA = 1.25
CLASH_SLACK = 0.1  # PDF: 1.2 A sphere minus 0.1 A tolerance


def dist(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def atom_coords(mol, conf_id=0, heavy_only=False):
    conf = mol.GetConformer(conf_id)
    coords = {}
    for atom in mol.GetAtoms():
        if heavy_only and atom.GetAtomicNum() == 1:
            continue
        idx = atom.GetIdx()
        p = conf.GetAtomPosition(idx)
        coords[idx] = (p.x, p.y, p.z)
    return coords


def hits_exclusion(pos, vol):
    return dist(pos, vol.center) < vol.radius - CLASH_SLACK


def pose_clashes(mol, conf_id, exclusions):
    # spec says ligand atom, not heavy-atom-only — Hs matter in tight pockets
    for pos in atom_coords(mol, conf_id).values():
        for vol in exclusions:
            if hits_exclusion(pos, vol):
                return True
    return False


def max_possible(sites):
    # Ceiling if every site were perfectly satisfied (d_i = 0 -> exp term = 1).
    return float(sum(s.weight for s in sites))


def matchable_ceiling(sites, atom_tags):
    # Ceiling over only the sites whose family has at least one matching ligand
    # atom. Families with no match (e.g. the Donor site on caffeine) can never
    # contribute, so this is the realistic upper bound for the pose.
    families = set()
    for fams in atom_tags.values():
        families |= set(fams)
    return float(sum(s.weight for s in sites if s.family in families))


def gaussian_score(atom_xyz, sites, atom_tags):
    total = 0.0
    for site in sites:
        best = None
        for idx, pos in atom_xyz.items():
            if site.family not in atom_tags.get(idx, ()):
                continue
            d = dist(pos, site.coord)
            if best is None or d < best:
                best = d
        if best is None:
            continue  # e.g. donor site on caffeine -> contributes 0
        total += site.weight * math.exp(-((best / GAUSS_SIGMA) ** 2))
    return total
