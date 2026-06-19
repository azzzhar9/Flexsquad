import os
import sys

import numpy as np

from .background import remove_background_vsharp
from .dipole import b0_from_affine
from .export import OUT_NII, save_chimap, to_ppm
from .io_bids import DATA_ROOT, load_echo_stack
from .mask import brain_mask
from .phase import local_field_from_phase, unwrap_echo_stack
from .star_qsm import star_reconstruct


def run(data_root=DATA_ROOT, out_path=OUT_NII):
    ref, mag, ph, tes = load_echo_stack(data_root)
    vox = tuple(float(z) for z in ref.header.get_zooms()[:3])

    mask = brain_mask(mag)
    ph = unwrap_echo_stack(ph, mask, vox)
    field = local_field_from_phase(ph, tes, mag, mask)
    tissue, inner = remove_background_vsharp(field, mask, vox)
    b0_dir = b0_from_affine(ref.affine)
    chi = star_reconstruct(tissue, inner, np.mean(mag, axis=-1), vox, b0_dir)
    return save_chimap(to_ppm(chi, inner), ref, out_path)


def main():
    root = os.environ.get("QSM_DATA_ROOT", DATA_ROOT)
    out = os.environ.get("QSM_OUT", OUT_NII)
    if len(sys.argv) > 1:
        root = sys.argv[1]
    if len(sys.argv) > 2:
        out = sys.argv[2]
    print("wrote", run(root, out), flush=True)


if __name__ == "__main__":
    main()
