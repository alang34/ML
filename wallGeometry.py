from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch
from torch import nn

from colloc import nearWallDistance, wallTriangles


class WallGeometry(nn.Module):
    def __init__(self, coefficients, origin, spacing, lengths, wake_start, *, axial_ends=None,
                 fin_edge=None):
        super().__init__()
        self.shape = coefficients.shape[:3]
        self.spacing = float(spacing)
        self.wake_start = float(wake_start)
        self.register_buffer("coefficients", coefficients.reshape(-1, 4), persistent=False)
        self.register_buffer("origin", origin, persistent=False)
        self.register_buffer("lengths", origin.new_tensor(lengths), persistent=False)
        ends = axial_ends if axial_ends is not None else (0.0, wake_start)
        self.register_buffer("axial_ends", origin.new_tensor(ends) / lengths[0], persistent=False)
        edge = fin_edge if fin_edge is not None else (wake_start, 0.0)
        self.register_buffer("fin_edge", origin.new_tensor(edge) / lengths[0], persistent=False)
        self.register_buffer("limit", origin.new_tensor(self.shape) - 2, persistent=False)
        self.register_buffer("offsets", torch.arange(-1, 3), persistent=False)

    @classmethod
    def fromCase(cls, case, spacing=0.015, *, cache_dir=None):
        triangles = wallTriangles(case)
        axial = triangles[..., 0].ravel()
        downstream = axial.max()
        axial_ends = (axial.min(), axial[axial >= downstream - 1e-6].mean())
        # Fit the straight trailing edge through the CAD root and tip rings.
        aft = triangles.reshape(-1, 3)
        aft = aft[(aft[:, 0] >= 3.0) & (aft[:, 0] <= case["wake_start_x"])]
        radius = np.linalg.norm(aft[:, 1:], axis=1)
        tip = radius.max()
        root = radius[radius < tip / 2].max()
        root_x = aft[np.isclose(radius, root, atol=1e-6, rtol=0), 0].max()
        tip_x = aft[np.isclose(radius, tip, atol=1e-6, rtol=0), 0].max()
        slope = (tip_x - root_x) / (tip - root)
        fin_edge = (root_x - slope * root, slope * case["cross_ref"])
        lengths = (case["l_ref"], case["cross_ref"], case["cross_ref"])
        cache_path = None
        if cache_dir is not None:
            # Bump the version when the distance or normal grid algorithm changes.
            key = sha256(f"wall-grid-v2:{spacing}:{'wall_stl' in case}:{triangles.shape}".encode())
            key.update(memoryview(np.ascontiguousarray(triangles)).cast("B"))
            cache_path = Path(cache_dir) / f"{key.hexdigest()}.npz"
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    coefficients, origin = cached["coefficients"], cached["origin"]
                if (coefficients.ndim == 4 and coefficients.shape[-1] == 4
                        and min(coefficients.shape[:3]) >= 4 and origin.shape == (3,)
                        and coefficients.dtype == origin.dtype == np.float32):
                    return cls(torch.from_numpy(coefficients), torch.from_numpy(origin),
                               spacing, lengths, case["wake_start_x"], axial_ends=axial_ends, fin_edge=fin_edge)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pass

        origin = triangles.min(axis=(0, 1)) - 0.14
        limit = triangles.max(axis=(0, 1)) + 0.14
        axes = [np.arange(lo, hi + spacing, spacing) for lo, hi in zip(origin, limit)]
        shape = tuple(map(len, axes))
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        # The gate is already zero by 82 mm, below this spline distance cap.
        distances, normals = nearWallDistance(grid, triangles, .12, return_normals=True, normal_radius=.01)
        if "wall_stl" not in case:
            # OpenFOAM boundary faces point out of the fluid and into the body.
            normals = -normals
        # Blend distance and normals with the same nonnegative spline weights.
        coefficients = np.concatenate((np.minimum(distances, .12).reshape(*shape, 1),
                                       normals.reshape(*shape, 3)), axis=-1)
        coefficients, origin = coefficients.astype(np.float32), origin.astype(np.float32)
        if cache_path is not None:
            temporary = None
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=cache_path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    np.savez(stream, coefficients=coefficients, origin=origin)
                temporary.replace(cache_path)
            except OSError:
                pass  # Training can proceed with the grid in memory.
            finally:
                if temporary is not None:
                    with suppress(OSError):
                        temporary.unlink(missing_ok=True)
        return cls(torch.from_numpy(coefficients), torch.from_numpy(origin),
                   spacing, lengths, case["wake_start_x"], axial_ends=axial_ends, fin_edge=fin_edge)

    @staticmethod
    def basis(t):
        s = 1 - t
        weights = torch.stack((s**3, 4 - 6*t.square() + 3*t**3,
                               4 - 6*s.square() + 3*s**3, t**3), dim=-1) / 6
        slopes = torch.stack((-3*s.square(), -12*t + 9*t.square(),
                              12*s - 9*s.square(), 3*t.square()), dim=-1) / 6
        return weights, slopes

    @staticmethod
    def smoothStep(t):
        t = t.clamp(0., 1.)
        tail = torch.where(t <= 0.5, t, 1 - t)
        value = tail**3 * (10 + tail * (-15 + 6*tail))
        return torch.where(t <= 0.5, value, 1 - value), 30 * t.square() * (1 - t).square()

    def lookupSpline(self, grid):
        rows = torch.where(((grid >= 1) & (grid < self.limit)).all(dim=1))[0]
        base = grid[rows].floor()
        i, j, k = (base.long().unsqueeze(-1) + self.offsets).unbind(dim=1)
        indices = (i[:, :, None, None] * self.shape[1] + j[:, None, :, None]) * self.shape[2]
        return rows, base, indices + k[:, None, None, :]

    def gateInputs(self, inputs, lookup=None, *, derivatives=False):
        xyz = inputs[:, :3] * self.lengths
        grid = (xyz - self.origin) / self.spacing
        rows, base, indices = self.lookupSpline(grid) if lookup is None else lookup
        weights, slopes = self.basis(grid[rows] - base)
        distance_values = self.coefficients[:, :1][indices]
        if derivatives:
            distance, jacobian = self.spline(distance_values, weights, slopes)
            gradient = jacobian[:, 0]
        else:
            distance = self.spline(distance_values, weights)
            gradient = None
        distance = distance[:, 0]
        aft, aft_slope = self.smoothStep((xyz[rows, 0] - self.wake_start + 0.02) / 0.06)
        width = 0.07 - 0.045 * aft
        shift = distance - 0.012
        gate, gate_slope = self.smoothStep(1 - shift / width)
        gate_gradient = None
        if derivatives:
            width_dx = -0.045 * aft_slope * self.lengths[0] / 0.06
            width_gradient = torch.stack((width_dx, torch.zeros_like(width_dx), torch.zeros_like(width_dx)), dim=1)
            gate_gradient = -gate_slope[:, None] * (
                gradient / width[:, None] - (shift / width.square())[:, None] * width_gradient
            )
        return (rows, base, indices), weights, slopes, distance, gradient, gate, gate_gradient

    def gateValues(self, inputs):
        lookup, _, _, _, _, gate, _ = self.gateInputs(inputs)
        return lookup[0], gate

    @torch.no_grad()
    def prepareLookup(self, inputs):
        lookup, _, _, _, _, gate, _ = self.gateInputs(inputs)
        return lookup, torch.where(gate > 0)[0]

    def spline(self, values, weights, slopes=None):
        wx, wy, wz = weights.unbind(dim=1)
        along_z = (values * wz[:, None, None, :, None]).sum(dim=3)
        along_yz = (along_z * wy[:, None, :, None]).sum(dim=2)
        fields = (along_yz * wx[..., None]).sum(dim=1)
        if slopes is None:
            return fields

        sx, sy, sz = slopes.unbind(dim=1)
        derivative_z = (values * sz[:, None, None, :, None]).sum(dim=3)
        derivative_yz = (along_z * sy[:, None, :, None]).sum(dim=2)
        derivative_zy = (derivative_z * wy[:, None, :, None]).sum(dim=2)
        jacobian = torch.stack(((along_yz * sx[..., None]).sum(dim=1),
                                (derivative_yz * wx[..., None]).sum(dim=1),
                                (derivative_zy * wx[..., None]).sum(dim=1)), dim=2)
        return fields, jacobian * (self.lengths / self.spacing)

    def forward(self, inputs, *, lookup=None):
        """Return wall distance, gate, and active physical normals with input-coordinate Jacobians."""
        stencil, weights, slopes, distance, gradient, gate, gate_gradient = self.gateInputs(
            inputs, lookup, derivatives=True,
        )
        rows, _, indices = stencil
        active = torch.where(gate > 0)[0]
        direction, direction_jacobian = self.spline(
            self.coefficients[:, 1:][indices[active]], weights[active], slopes[active],
        )
        magnitude_squared = direction.square().sum(dim=1, keepdim=True)
        scale = magnitude_squared.clamp_min(1e-12).sqrt()
        normal = direction / scale
        scale_jacobian = (normal[:, None, :] @ direction_jacobian) * (magnitude_squared >= 1e-12)[:, :, None]
        normal_jacobian = (direction_jacobian - normal[:, :, None] * scale_jacobian) / scale[:, :, None]
        normal = inputs.new_zeros((len(rows), 3)).index_copy(0, active, normal)
        normal_jacobian = inputs.new_zeros((len(rows), 3, 3)).index_copy(0, active, normal_jacobian)
        return rows, distance, gradient, gate, gate_gradient, normal, normal_jacobian
