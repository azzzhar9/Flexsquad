"""Generate minimal synthetic MEGRE-like data for local QSM smoke tests.

The phase is produced through the real forward dipole model (field = D conv chi)
plus a smooth background field, so the inversion, V-SHARP, calcification ROI and
sign-resolution all get exercised the way they would on real data.
"""
import json
import os

import nibabel as nib
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "data", "sub-1", "anat")
TES = [4.0, 12.0, 20.0, 28.0]
GAMMA = 42.577478518e6
B0 = 7.0
VOX = (1.0, 1.0, 1.2)


def forward_field(chi, vox):
    # Dipole field of a susceptibility distribution, B0 along the 3rd axis.
    nx, ny, nz = chi.shape
    kx = np.fft.fftfreq(nx, d=vox[0]) * 2 * np.pi
    ky = np.fft.fftfreq(ny, d=vox[1]) * 2 * np.pi
    kz = np.fft.fftfreq(nz, d=vox[2]) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = np.maximum(KX * KX + KY * KY + KZ * KZ, 1e-12)
    D = 1.0 / 3.0 - (KZ * KZ) / k2
    D[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(np.fft.fftn(chi) * D))


def build():
    shape = (48, 48, 32)
    os.makedirs(ROOT, exist_ok=True)

    xx, yy, zz = np.meshgrid(
        np.linspace(-1, 1, shape[0]),
        np.linspace(-1, 1, shape[1]),
        np.linspace(-1, 1, shape[2]),
        indexing="ij",
    )
    radius = np.sqrt(xx * xx + yy * yy + zz * zz)
    brain = radius < 0.85

    chi = np.zeros(shape, dtype=np.float64)
    chi[brain] = 0.05e-6
    labels = np.zeros(shape, dtype=np.int16)
    labels[brain] = 1  # generic tissue

    # Deep gray-matter nuclei with distinct susceptibilities (drive Slope Error
    # and dNRMSE_DGM); ids 10/11/12.
    dgm = [
        ((10, 14), (24, 28), (14, 18), 0.10e-6, 10),
        ((34, 38), (24, 28), (14, 18), 0.15e-6, 11),
        ((22, 26), (34, 38), (14, 18), 0.20e-6, 12),
    ]
    for xs, ys, zs, val, lab in dgm:
        chi[xs[0]:xs[1], ys[0]:ys[1], zs[0]:zs[1]] = val
        labels[xs[0]:xs[1], ys[0]:ys[1], zs[0]:zs[1]] = lab

    # Calcification: diamagnetic (chi < 0), spread over enough voxels that its
    # dipole field stays below the per-voxel phase-wrap (Nyquist) limit at the
    # longest echo, so it is recoverable by the smoke test. Label id 20.
    chi[16:28, 16:28, 12:20] = -0.9e-6
    labels[16:28, 16:28, 12:20] = 20

    # Blood vessel surrogate (label 4) for dNRMSE_Blood in evaluate.py.
    chi[8:10, 8:40, 8:28] = 0.30e-6
    labels[8:10, 8:40, 8:28] = 4

    local = forward_field(chi, VOX) * brain
    background = 0.25e-6 * (xx + 0.5 * yy + zz * zz)  # smooth, removed by V-SHARP
    total_field = local + background

    rng = np.random.default_rng(0)
    profile = np.clip(0.9 - radius, 0.0, None)

    affine = np.diag([VOX[0], VOX[1], VOX[2], 1.0])
    for i, te_ms in enumerate(TES, start=1):
        te = te_ms * 1e-3
        phase = 2.0 * np.pi * GAMMA * B0 * te * total_field
        phase = np.angle(np.exp(1j * phase))
        decay = np.exp(-te_ms / 30.0)
        mag = brain.astype(np.float64) * (40.0 + 80.0 * profile) * decay
        mag += brain.astype(np.float64) * rng.normal(0.0, 1.5, shape)
        mag = np.clip(mag, 0.0, None)

        mag_path = os.path.join(ROOT, f"sub-1_echo-{i}_part-mag_MEGRE.nii")
        ph_path = os.path.join(ROOT, f"sub-1_echo-{i}_part-phase_MEGRE.nii")
        js_path = os.path.join(ROOT, f"sub-1_echo-{i}_part-mag_MEGRE.json")

        nib.save(nib.Nifti1Image(mag.astype(np.float32), affine), mag_path)
        nib.save(nib.Nifti1Image(phase.astype(np.float32), affine), ph_path)
        with open(js_path, "w", encoding="utf-8") as fh:
            json.dump({"EchoTime": te_ms / 1000.0, "MagneticFieldStrength": 7.0}, fh)

    # Ground-truth chi (ppm) and structure labels, for evaluate.py / tune.py.
    deriv = os.path.join(os.path.dirname(__file__), "data", "derivatives", "qsm", "sub-1", "anat")
    os.makedirs(deriv, exist_ok=True)
    gt_ppm = (chi * 1e6 * brain).astype(np.float32)
    nib.save(nib.Nifti1Image(gt_ppm, affine), os.path.join(deriv, "sub-1_MEGRE_Chimap_GT.nii"))
    nib.save(nib.Nifti1Image(labels, affine), os.path.join(deriv, "sub-1_labels.nii"))


if __name__ == "__main__":
    build()
    print(f"synthetic data in {ROOT}")
