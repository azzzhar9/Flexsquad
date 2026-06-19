import json


class Site:
    __slots__ = ("family", "x", "y", "z", "weight")

    def __init__(self, family, x, y, z, weight):
        self.family = family
        self.x = x
        self.y = y
        self.z = z
        self.weight = weight

    @property
    def coord(self):
        return (self.x, self.y, self.z)


class Exclusion:
    __slots__ = ("x", "y", "z", "radius")

    def __init__(self, x, y, z, radius=1.2):
        self.x = x
        self.y = y
        self.z = z
        self.radius = radius

    @property
    def center(self):
        return (self.x, self.y, self.z)


class Target:
    __slots__ = ("name", "smiles", "sites", "excluded")

    def __init__(self, name, smiles, sites, excluded):
        self.name = name
        self.smiles = smiles
        self.sites = sites
        self.excluded = excluded


def load_targets(path):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    out = []
    for name in raw:
        row = raw[name]
        sites = [
            Site(s["family"], s["x"], s["y"], s["z"], s["weight"])
            for s in row["interaction_sites"]
        ]
        excluded = [
            Exclusion(e["x"], e["y"], e["z"], e.get("radius", 1.2))
            for e in row["excluded_volumes"]
        ]
        out.append(Target(name, row["smiles"], sites, excluded))
    return out
