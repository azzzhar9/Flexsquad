import numpy as np
from scipy.optimize import minimize

from .scoring import CLASH_SLACK, atom_coords, gaussian_score, hits_exclusion


def polish_pose(mol, sites, exclusions, atom_tags, maxiter=50):
    conf = mol.GetConformer(0)
    n = mol.GetNumAtoms()
    base = np.zeros((n, 3))
    for i in range(n):
        p = conf.GetAtomPosition(i)
        base[i] = (p.x, p.y, p.z)

    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]

    def move(x):
        rx, ry, rz, tx, ty, tz = x
        cx, cy, cz = np.cos([rx, ry, rz])
        sx, sy, sz = np.sin([rx, ry, rz])
        rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        rot = rz_m @ ry_m @ rx_m
        out = base @ rot.T
        out[:, 0] += tx
        out[:, 1] += ty
        out[:, 2] += tz
        return out

    def objective(x):
        moved = move(x)
        for i in range(n):
            pos = tuple(moved[i])
            for vol in exclusions:
                if hits_exclusion(pos, vol):
                    return 1e6
        heavy_xyz = {i: tuple(moved[i]) for i in heavy_idx}
        return -gaussian_score(heavy_xyz, sites, atom_tags)

    res = minimize(objective, np.zeros(6), method="Powell", options={"maxiter": maxiter})
    score = gaussian_score(atom_coords(mol, 0, heavy_only=True), sites, atom_tags)
    if res.fun >= 1e5:
        return score

    moved = move(res.x)
    for i in range(n):
        pos = tuple(moved[i])
        for vol in exclusions:
            if hits_exclusion(pos, vol):
                return score
    for i in range(n):
        conf.SetAtomPosition(i, moved[i].tolist())
    return gaussian_score(atom_coords(mol, 0, heavy_only=True), sites, atom_tags)
