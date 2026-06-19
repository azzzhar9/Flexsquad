import numpy as np

GAMMA = 42.577478518e6
B0 = 7.0

# MR phase convention: phi = PHASE_SIGN * gamma * B0 * (D conv chi) * TE.
# If the recovered chi map comes out globally inverted (e.g. paramagnetic
# veins reading diamagnetic, or Slope Error ~2), flip this to -1.0. The
# detrended metrics (dNRMSE*) absorb a global sign flip, but NRMSE and
# Slope Error do NOT -- so this knob matters and must match the dataset.
PHASE_SIGN = 1.0


def _to_radians(ph):
    finite = ph[np.isfinite(ph)]
    if finite.size == 0:
        return ph
    if np.max(np.abs(finite)) > np.pi * 1.5:
        return ph * (np.pi / 4096.0)
    return ph


def _laplacian3d(arr):
    return (
        np.roll(arr, 1, 0)
        + np.roll(arr, -1, 0)
        + np.roll(arr, 1, 1)
        + np.roll(arr, -1, 1)
        + np.roll(arr, 1, 2)
        + np.roll(arr, -1, 2)
        - 6.0 * arr
    )


def _poisson_reconstruct(lap_phi):
    # Invert with the SAME discrete 6-point stencil used in _laplacian3d (the
    # eigenvalue of a unit-spacing +/-1 roll is 2cos(w) - 2). Dividing by the
    # continuous k^2 instead mismatches the forward operator and shrinks the
    # recovered phase amplitude. Unwrapping is voxel-size independent.
    nx, ny, nz = lap_phi.shape
    wx = 2.0 * np.cos(2.0 * np.pi * np.fft.fftfreq(nx)) - 2.0
    wy = 2.0 * np.cos(2.0 * np.pi * np.fft.fftfreq(ny)) - 2.0
    wz = 2.0 * np.cos(2.0 * np.pi * np.fft.fftfreq(nz)) - 2.0
    WX, WY, WZ = np.meshgrid(wx, wy, wz, indexing="ij")
    denom = WX + WY + WZ
    denom[0, 0, 0] = 1.0

    lap_k = np.fft.fftn(lap_phi)
    phi_k = lap_k / denom
    phi_k[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(phi_k))


def laplacian_unwrap3d(phi_wrapped):
    ix = np.exp(1j * phi_wrapped)
    lap = _laplacian3d(ix)
    lap_phi = np.imag(np.conj(ix) * lap)
    return _poisson_reconstruct(lap_phi)


def unwrap_volume(phi_wrapped):
    return laplacian_unwrap3d(phi_wrapped)


def unwrap_echo_stack(ph_stack, mask, voxel_size_mm):
    out = np.zeros_like(ph_stack)
    for e in range(ph_stack.shape[-1]):
        vol = _to_radians(ph_stack[..., e])
        uw = unwrap_volume(vol)
        ref = np.median(uw[mask > 0]) if np.any(mask) else 0.0
        out[..., e] = uw - ref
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
