import numpy as np


def b0_from_affine(affine):
    # Scanner B0 lies along world +z. The dipole kernel lives on the image
    # voxel grid, so express that world direction in the voxel axis frame:
    # strip voxel scaling from the affine to get the voxel->world rotation,
    # then map world z back through its transpose.
    rot = np.asarray(affine, dtype=float)[:3, :3]
    norms = np.linalg.norm(rot, axis=0)
    norms[norms == 0] = 1.0
    rot = rot / norms
    b0_vox = rot.T @ np.array([0.0, 0.0, 1.0])
    n = np.linalg.norm(b0_vox)
    if n < 1e-8:
        return (0.0, 0.0, 1.0)
    return tuple(b0_vox / n)


def dipole_kernel(shape, voxel_size_mm, b0=(0.0, 0.0, 1.0)):
    nx, ny, nz = shape
    vx, vy, vz = voxel_size_mm

    kx = np.fft.fftfreq(nx, d=vx) * 2 * np.pi
    ky = np.fft.fftfreq(ny, d=vy) * 2 * np.pi
    kz = np.fft.fftfreq(nz, d=vz) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")

    bx, by, bz = b0
    bn = (bx * bx + by * by + bz * bz) ** 0.5
    bx, by, bz = bx / bn, by / bn, bz / bn

    kb = KX * bx + KY * by + KZ * bz
    k2 = np.maximum(KX * KX + KY * KY + KZ * KZ, 1e-12)
    D = 1.0 / 3.0 - (kb * kb) / k2
    D[0, 0, 0] = 0.0
    return D


def field_from_chi(chi, D):
    return np.real(np.fft.ifftn(np.fft.fftn(chi) * D))
