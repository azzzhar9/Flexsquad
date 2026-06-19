import json
import os
import re
from glob import glob

import nibabel as nib
import numpy as np

DATA_ROOT = "/app/data/sub-1/anat"
FALLBACK_TES_MS = [4.0, 12.0, 20.0, 28.0]


def te_from_json(path):
    with open(path, encoding="utf-8") as fh:
        meta = json.load(fh)
    if "EchoTime" not in meta:
        return None
    t = float(meta["EchoTime"])
    return t * 1000.0 if t < 1.0 else t


def file_kind(name):
    low = name.lower()
    if "part-mag" in low or "_mag" in low:
        return "mag"
    if "part-phase" in low or "_ph" in low or "phase" in low:
        return "phase"
    return None


def echo_num(name):
    m = re.search(r"echo-(\d+)", name, re.I)
    return int(m.group(1)) if m else None


def json_sidecar(nii_path):
    base = nii_path[:-3] if nii_path.endswith(".gz") else nii_path
    js = base.replace(".nii", ".json")
    return js if os.path.isfile(js) else None


def pair_echoes(root=DATA_ROOT):
    files = glob(os.path.join(root, "**", "*.nii"), recursive=True)
    files += glob(os.path.join(root, "**", "*.nii.gz"), recursive=True)

    slots = {}
    for path in sorted(set(files)):
        base = os.path.basename(path)
        kind = file_kind(base)
        num = echo_num(base)
        if kind is None or num is None:
            continue

        te = None
        js = json_sidecar(path)
        if js:
            te = te_from_json(js)
        if te is None and num - 1 < len(FALLBACK_TES_MS):
            te = FALLBACK_TES_MS[num - 1]

        slot = slots.setdefault(num, {"mag": None, "phase": None, "te_ms": te})
        slot[kind] = path
        if te is not None:
            slot["te_ms"] = te

    pairs = [slots[k] for k in sorted(slots) if slots[k]["mag"] and slots[k]["phase"]]
    if not pairs:
        raise FileNotFoundError("no mag/phase pairs under %s" % root)
    return pairs


def find_4d_pair(root=DATA_ROOT):
    files = glob(os.path.join(root, "**", "*.nii"), recursive=True)
    files += glob(os.path.join(root, "**", "*.nii.gz"), recursive=True)
    mag = phase = None
    for path in sorted(set(files)):
        kind = file_kind(os.path.basename(path))
        if kind == "mag" and mag is None:
            mag = path
        elif kind == "phase" and phase is None:
            phase = path
    return mag, phase


def tes_for_4d(root, n_echoes):
    found = []
    for js in sorted(glob(os.path.join(root, "**", "*.json"), recursive=True)):
        try:
            with open(js, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            continue
        et = meta.get("EchoTime")
        if et is None:
            continue
        vals = et if isinstance(et, (list, tuple)) else [et]
        for v in vals:
            v = float(v)
            found.append(v * 1000.0 if v < 1.0 else v)

    found = sorted(set(found))
    if len(found) >= n_echoes:
        return np.array(found[:n_echoes])
    return np.array(FALLBACK_TES_MS[:n_echoes])


def load_4d_stack(root=DATA_ROOT):
    # Fallback for data stored as a single 4D magnitude + 4D phase file
    # (no per-echo "echo-N" naming for pair_echoes to key on).
    mag_path, ph_path = find_4d_pair(root)
    if not mag_path or not ph_path:
        raise FileNotFoundError("no mag/phase data under %s" % root)

    ref_img = nib.load(mag_path)
    mag = np.asarray(ref_img.dataobj, dtype=np.float64)
    ph = np.asarray(nib.load(ph_path).dataobj, dtype=np.float64)
    if mag.ndim == 3:
        mag = mag[..., None]
        ph = ph[..., None]
    n = min(mag.shape[-1], ph.shape[-1])
    tes = tes_for_4d(root, n)
    return ref_img, mag[..., :n], ph[..., :n], tes


def load_echo_stack(root=DATA_ROOT):
    try:
        pairs = pair_echoes(root)
    except FileNotFoundError:
        return load_4d_stack(root)
    ref_img = nib.load(pairs[0]["mag"])
    mag0 = np.asarray(ref_img.dataobj, dtype=np.float64)
    ph0 = np.asarray(nib.load(pairs[0]["phase"]).dataobj, dtype=np.float64)

    if mag0.ndim == 4:
        n = len(pairs)
        return ref_img, mag0[..., :n], ph0[..., :n], np.array([p["te_ms"] for p in pairs])

    mags, phs, tes = [], [], []
    for p in pairs:
        mags.append(np.asarray(nib.load(p["mag"]).dataobj, dtype=np.float64))
        phs.append(np.asarray(nib.load(p["phase"]).dataobj, dtype=np.float64))
        tes.append(p["te_ms"])
    return ref_img, np.stack(mags, -1), np.stack(phs, -1), np.array(tes)
