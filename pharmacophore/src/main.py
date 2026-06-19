import os
import sys

from .aligner import find_best_pose
from .features import perceive
from .scoring import matchable_ceiling, max_possible
from .targets import load_targets
from .writer import write_poses

TARGETS = os.environ.get("TARGETS_JSON", "/root/data/targets.json")
OUT_SDF = os.environ.get("OUTPUT_SDF", "/root/results/docked_poses.sdf")


def main():
    tpath = sys.argv[1] if len(sys.argv) > 1 else TARGETS
    opath = sys.argv[2] if len(sys.argv) > 2 else OUT_SDF
    os.makedirs(os.path.dirname(opath) or ".", exist_ok=True)

    rows = []
    for i, tgt in enumerate(load_targets(tpath)):
        print("aligning %s ..." % tgt.name, flush=True)
        mol, sc = find_best_pose(tgt, seed=17 + i)

        tags, _ = perceive(mol, 0)
        possible = max_possible(tgt.sites)
        ceiling = matchable_ceiling(tgt.sites, tags)
        pct = 100.0 * sc / possible if possible else 0.0
        pct_ceiling = 100.0 * sc / ceiling if ceiling else 0.0

        rows.append({
            "name": tgt.name, "smiles": tgt.smiles, "mol": mol, "score": sc,
            "possible": possible, "ceiling": ceiling,
            "percent": pct, "percent_ceiling": pct_ceiling,
            "excluded": tgt.excluded,
        })
        print("  score=%.4f  possible=%.4f (%.1f%%)  matchable_ceiling=%.4f (%.1f%%)"
              % (sc, possible, pct, ceiling, pct_ceiling), flush=True)

    write_poses(opath, rows, {r["name"]: r["excluded"] for r in rows})
    print("wrote %d poses -> %s" % (len(rows), opath), flush=True)


if __name__ == "__main__":
    main()
