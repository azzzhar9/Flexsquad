import numpy as np

GAMMA = 42.577478518e6
B0 = 7.0

# MR phase convention: phi = PHASE_SIGN * gamma * B0 * (D conv chi) * TE.
PHASE_SIGN = 1.0


def _to_radians(ph):
    finite = ph[np.isfinite(ph)]
    if finite.size == 0:
        return ph
    if np.max(np.abs(finite)) > np.pi * 1.5:
        return ph * (np.pi / 4096.0)
    return ph


def _laplacian3d(arr, voxel_size_mm):
    vx, vy, vz = voxel_size_mm
    lap = np.zeros_like(arr)
    lap += (np.roll(arr, 1, 0) + np.roll(arr, -1, 0) - 2.0 * arr) / (vx * vx)
    lap += (np.roll(arr, 1, 1) + np.roll(arr, -1, 1) - 2.0 * arr) / (vy * vy)
    lap += (np.roll(arr, 1, 2) + np.roll(arr, -1, 2) - 2.0 * arr) / (vz * vz)
    return lap


def _poisson_reconstruct(lap_phi, voxel_size_mm):
    nx, ny, nz = lap_phi.shape
    vx, vy, vz = voxel_size_mm
    kx = np.fft.fftfreq(nx, d=vx) * 2.0 * np.pi
    ky = np.fft.fftfreq(ny, d=vy) * 2.0 * np.pi
    kz = np.fft.fftfreq(nz, d=vz) * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    denom = KX * KX + KY * KY + KZ * KZ
    denom[0, 0, 0] = 1.0

    lap_k = np.fft.fftn(lap_phi)
    phi_k = lap_k / denom
    phi_k[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(phi_k))


def laplacian_unwrap3d(phi_wrapped, voxel_size_mm):
    ix = np.exp(1j * phi_wrapped)
    lap = _laplacian3d(ix, voxel_size_mm)
    lap_phi = np.imag(np.conj(ix) * lap)
    return _poisson_reconstruct(lap_phi, voxel_size_mm)


def unwrap_volume(phi_wrapped, voxel_size_mm):
    # Sequential axis unwrapping (skimage) is more stable on synthetic and
    # clinical-scale volumes than our single-pass Laplacian FFT solver here.
    try:
        from skimage.restoration import unwrap_phase

        out = np.asarray(phi_wrapped, dtype=np.float64)
        for ax in range(3):
            out = np.swapaxes(out, ax, -1)
            out = unwrap_phase(out)
            out = np.swapaxes(out, ax, -1)
        return out
    except ImportError:
        return laplacian_unwrap3d(phi_wrapped, voxel_size_mm)


def unwrap_echo_stack(ph_stack, mask, voxel_size_mm):
    out = np.zeros_like(ph_stack)
    rad = _to_radians(ph_stack)
    for e in range(ph_stack.shape[-1]):
        uw = unwrap_volume(rad[..., e], voxel_size_mm)
        ref = np.median(uw[mask > 0]) if np.any(mask) else 0.0
        out[..., e] = uw - ref
    # Remove any remaining TE wraps after spatial unwrapping.
    for idx in np.argwhere(mask > 0):
        i, j, k = idx
        series = np.unwrap(out[i, j, k, :])
        out[i, j, k, :] = series - np.mean(series)
    return out


def local_field_from_phase(ph_stack, tes_ms, mag_stack, mask):
    tes = tes_ms * 1e-3
    weights = mag_stack / np.maximum(np.max(mag_stack, axis=-1, keepdims=True), 1e-6)
    weights = weights * mask[..., None]

    mean_te = np.mean(tes)
    dte = tes - mean_te
    mean_ph = np.sum(weights * ph_stack, axis=-1) / np.maximum(np.sum(weights, axis=-1), 1e-6)
    dph = ph_stack - mean_ph[..., None]

    wnorm = np.sum(weights * (dte ** 2), axis=-1)
    slope = np.sum(weights * dte * dph, axis=-1) / np.maximum(wnorm, 1e-12)
    field = PHASE_SIGN * slope / (2.0 * np.pi * GAMMA * B0)
    return field * mask
