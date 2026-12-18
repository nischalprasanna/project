"""Map each detector to a position in a 3D (time, row, column) grid.

The MLP decoder ignores geometry: it sees the detectors as a flat vector.
The CNN decoder needs to know *where* each detector sits so that convolution
filters can look at neighbouring stabilizers. Stim annotates every detector with
coordinates ``(x, y, t)``:

* ``x, y``: the position of the measure (ancilla) qubit. In Stim's rotated surface
  code these are even integers from ``0`` to ``2 * d``.
* ``t``: the round. ``t = 0`` is the first round, which only has Z-type detectors
  because the data qubits start in |0>, so only Z stabilizers have a known value.
  ``t = d`` holds the detectors built from the final data-qubit measurements, which
  again only reconstruct Z stabilizers.

So the detectors fit in a grid of shape ``(d + 1, d + 1, d + 1)`` = (time, row, col),
with ``row = y / 2`` and ``col = x / 2``. Many grid cells stay empty, because
stabilizers sit on a checkerboard and the first and last time slices are only
half-filled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim


@dataclass(frozen=True)
class DetectorLayout:
    """Where each detector lives in the (time, row, col) grid.

    Attributes:
        shape: ``(T, H, W)`` grid shape.
        t, row, col: integer arrays of length ``num_detectors``. Detector ``i`` sits at
            ``(t[i], row[i], col[i])``.
        is_z: boolean array of length ``num_detectors``, True for Z-type stabilizers.
        type_map: float array of shape ``(H, W)``: +1 where a Z stabilizer sits,
            -1 for X stabilizers, 0 where there is no stabilizer. The CNN gets this as
            a constant extra input channel, so it can tell the two stabilizer types
            apart.
    """

    shape: tuple[int, int, int]
    t: np.ndarray
    row: np.ndarray
    col: np.ndarray
    is_z: np.ndarray
    type_map: np.ndarray

    @property
    def num_detectors(self) -> int:
        return len(self.t)

    def to_grid(self, detectors: np.ndarray) -> np.ndarray:
        """Scatter flat detector vectors into the grid.

        Args:
            detectors: array of shape ``(shots, num_detectors)``.

        Returns:
            float32 array of shape ``(shots, T, H, W)``. Empty cells are 0.
        """
        shots = detectors.shape[0]
        grid = np.zeros((shots, *self.shape), dtype=np.float32)
        grid[:, self.t, self.row, self.col] = detectors
        return grid


def detector_layout(circuit: stim.Circuit) -> DetectorLayout:
    """Build the :class:`DetectorLayout` for a Stim surface code circuit."""
    coords = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    if len(coords) != n:
        raise ValueError("every detector needs coordinates")

    xyt = np.array([coords[i][:3] for i in range(n)], dtype=float)
    x, y, t = xyt[:, 0], xyt[:, 1], xyt[:, 2]
    if np.any(x % 2) or np.any(y % 2):
        raise ValueError("expected even x, y detector coordinates (Stim rotated surface code)")

    col = (x // 2).astype(np.int64)
    row = (y // 2).astype(np.int64)
    t_idx = t.astype(np.int64)
    shape = (int(t_idx.max()) + 1, int(row.max()) + 1, int(col.max()) + 1)

    # Z-type stabilizers are exactly the ones that already have detectors in round 0
    # (see the module docstring). Every other stabilizer position is X-type.
    z_positions = {(r, c) for r, c, tt in zip(row, col, t_idx) if tt == 0}
    is_z = np.array([(r, c) in z_positions for r, c in zip(row, col)])

    type_map = np.zeros(shape[1:], dtype=np.float32)
    for r, c, z in zip(row, col, is_z):
        type_map[r, c] = 1.0 if z else -1.0

    # Sanity check: two detectors must never share a grid cell.
    flat = (t_idx * shape[1] + row) * shape[2] + col
    if len(np.unique(flat)) != n:
        raise ValueError("two detectors map to the same grid cell")

    return DetectorLayout(shape=shape, t=t_idx, row=row, col=col, is_z=is_z, type_map=type_map)
