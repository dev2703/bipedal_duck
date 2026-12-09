# SPDX-License-Identifier: Apache-2.0
"""Rigid-body inertia helpers shared by the MuJoCo loader and the CAD exporter (kg, m, kg*m^2)."""

import numpy as np


def box_inertia(mass_kg: float, size_m: tuple[float, float, float]) -> np.ndarray:
    """Return the 3x3 diagonal inertia of a solid box about its CoM, axes along ``size_m``."""
    dx, dy, dz = (float(v) for v in size_m)
    if not (np.isfinite(mass_kg) and mass_kg > 0):
        raise ValueError("box_inertia requires a finite mass_kg > 0")
    if not all(np.isfinite(v) and v > 0 for v in (dx, dy, dz)):
        raise ValueError("box_inertia requires finite size_m entries > 0")
    # mass * (...) / 12 (not mass / 12 * (...)): keeps float results bit-identical to the old code
    return np.diag(
        [
            mass_kg * (dy * dy + dz * dz) / 12.0,
            mass_kg * (dx * dx + dz * dz) / 12.0,
            mass_kg * (dx * dx + dy * dy) / 12.0,
        ]
    )


def parallel_axis(
    inertia_com: np.ndarray, mass_kg: float, offset_m: tuple[float, float, float] | np.ndarray
) -> np.ndarray:
    """Shift a CoM inertia tensor by ``offset_m`` (parallel-axis theorem); returns shape (3, 3)."""
    inertia = np.asarray(inertia_com, dtype=float)
    r = np.asarray(offset_m, dtype=float)
    if inertia.shape != (3, 3) or r.shape != (3,):
        raise ValueError("parallel_axis expects a (3, 3) inertia and a length-3 offset")
    if not (np.isfinite(inertia).all() and np.isfinite(r).all() and np.isfinite(mass_kg)):
        raise ValueError("parallel_axis inputs must be finite")
    if mass_kg < 0:
        raise ValueError("parallel_axis requires mass_kg >= 0")
    return inertia + mass_kg * (np.dot(r, r) * np.eye(3) - np.outer(r, r))


def validated_inertia(
    inertia: np.ndarray, name: str = "inertia"
) -> tuple[float, float, float, float, float, float]:
    """Check ``inertia`` is a physical tensor; return ``(ixx, iyy, izz, ixy, ixz, iyz)``.

    That order matches MuJoCo ``fullinertia``. Raises ``ValueError`` unless the tensor is a finite,
    symmetric, positive-definite (3, 3) matrix satisfying the triangle inequality.
    """
    mat = np.asarray(inertia, dtype=float)
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        raise ValueError(f"{name} must be a finite (3, 3) matrix")
    if not np.allclose(mat, mat.T, atol=1e-9):
        raise ValueError(f"{name} must be symmetric")
    eig = np.linalg.eigvalsh((mat + mat.T) / 2.0)
    if eig[0] <= 0:
        raise ValueError(f"{name} must be positive definite (eigenvalues {eig.tolist()})")
    if eig[0] + eig[1] < eig[2] - 1e-12:
        raise ValueError(f"{name} violates the triangle inequality (eigenvalues {eig.tolist()})")
    return (
        float(mat[0, 0]),
        float(mat[1, 1]),
        float(mat[2, 2]),
        float(mat[0, 1]),
        float(mat[0, 2]),
        float(mat[1, 2]),
    )
