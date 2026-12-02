"""Cell-centered momentum stencil for the archived, zero-blending CFD cases."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MOMENTUM_CHUNK_ROWS = 16384


@dataclass
class StencilBatch:
    inputs: torch.Tensor
    reference: torch.Tensor
    centers: torch.Tensor
    grad_cells: torch.Tensor
    grad_neighbours: torch.Tensor
    grad_coefficients: torch.Tensor
    grad_offsets: torch.Tensor
    ghost_values: torch.Tensor
    owner: torch.Tensor
    neighbour: torch.Tensor
    face_offsets: torch.Tensor
    area: torch.Tensor
    weight: torch.Tensor
    delta: torch.Tensor
    correction: torch.Tensor
    phi: torch.Tensor
    mu: torch.Tensor
    row_cells: torch.Tensor
    row_faces: torch.Tensor
    signed_inverse_volume: torch.Tensor
    output_cells: torch.Tensor
    speed: float
    density: float
    wall_rows: torch.Tensor = None
    wall_ghosts: torch.Tensor = None
    wall_coefficients: torch.Tensor = None

    @property
    def count(self):
        return len(self.output_cells)

    def cellCenters(self, coordinate_lengths):
        return self.centers

    def terms(self, fields):
        """Return advection, pressure, viscous Laplacian, stress and mass imbalance in SI units."""
        fields = torch.cat((fields, self.ghost_values))
        cell = fields[self.grad_cells]
        neighbours = fields[self.grad_neighbours]
        difference = neighbours - cell[:, None]
        gradient = (self.grad_coefficients[..., None] * difference[..., None, :]).sum(dim=1)
        extrapolated = (self.grad_offsets[..., None] * gradient[:, None]).sum(dim=2)
        one = torch.ones_like(extrapolated)
        upper = difference.amax(dim=1, keepdim=True).clamp_min(0)
        lower = difference.amin(dim=1, keepdim=True).clamp_max(0)
        bound = torch.where(extrapolated >= 0, upper, lower)
        active = extrapolated.abs() > 1e-14
        limit = torch.where(active, bound / torch.where(active, extrapolated, one), one)
        gradient = gradient * limit.clamp(0, 1).amin(dim=1)[:, None]

        u = cell[:, :3]
        grad_u = gradient[..., :3]
        own, nei = self.owner, self.neighbour
        weight = self.weight[:, None]
        forward = self.phi > 0
        up = torch.where(forward, own, nei)
        down = torch.where(forward, nei, own)
        up_offset = torch.where(forward[:, None], self.face_offsets[:, 0], self.face_offsets[:, 1])
        corr = (up_offset[..., None] * grad_u[up]).sum(dim=1)
        max_corr = torch.where(forward[:, None], 1 - weight, weight) * (u[down] - u[up])
        corr_norm2 = corr.square().sum(dim=1, keepdim=True)
        corr = corr * ((corr * max_corr).sum(dim=1, keepdim=True) / corr_norm2.clamp_min(1e-30)).clamp(0, 1)

        def integrate(face):
            contribution = face[self.row_faces] * self.signed_inverse_volume[:, None]
            return contribution.new_zeros((self.count, face.shape[1])).index_add(
                0, self.row_cells, contribution
            )

        mass = integrate(self.phi[:, None])
        advection = integrate((u[up] + corr) * self.phi[:, None])
        pressure = gradient[self.output_cells, :, 3]

        grad_face = weight[..., None] * grad_u[own] + (1 - weight[..., None]) * grad_u[nei]
        normal_grad = self.delta[:, None] * (u[nei] - u[own])
        normal_correction = (self.correction[..., None] * grad_face).sum(dim=1)
        limiter = (torch.linalg.vector_norm(normal_grad, dim=1) /
                   (torch.linalg.vector_norm(normal_correction, dim=1) + 2e-15)).clamp_max(1)
        laplacian = integrate((normal_grad + limiter[:, None] * normal_correction) *
                              (torch.linalg.vector_norm(self.area, dim=1) * self.mu[:, 0])[:, None])

        trace = grad_u.diagonal(dim1=1, dim2=2).sum(dim=1)
        identity = torch.eye(3, device=u.device, dtype=u.dtype)
        stress = grad_u - (2 / 3) * trace[:, None, None] * identity
        stress_face = (weight[..., None] * self.mu[:, 1, None, None] * stress[own] +
                       (1 - weight[..., None]) * self.mu[:, 2, None, None] * stress[nei])
        transpose_stress = integrate((stress_face * self.area[:, None]).sum(dim=2))
        if self.wall_rows is not None:
            rows = self.wall_rows
            area = self.wall_coefficients[:, :3]
            area_mag = torch.linalg.vector_norm(area, dim=1, keepdim=True)
            normal = area / area_mag
            delta, mu, phi = self.wall_coefficients[:, 3:].split(1, dim=1)
            ghost = self.ghost_values[self.wall_ghosts, :3]
            owner = self.output_cells[rows]
            sn_grad = delta * (ghost - u[owner])
            patch_gradient = grad_u[owner]
            patch_gradient = patch_gradient + normal[:, :, None] * (
                sn_grad - (normal[:, :, None] * patch_gradient).sum(dim=1))[:, None]
            trace = patch_gradient.diagonal(dim1=1, dim2=2).sum(dim=1)
            patch_stress = patch_gradient - (2 / 3) * trace[:, None, None] * identity
            advection = advection.index_add(0, rows, phi * ghost)
            mass = mass.index_add(0, rows, phi)
            laplacian = laplacian.index_add(0, rows, mu * area_mag * sn_grad)
            transpose_stress = transpose_stress.index_add(0, rows, mu * (patch_stress * area[:, None]).sum(dim=2))
        return advection - u[self.output_cells] * mass, pressure, laplacian, transpose_stress, mass


class CFDStencil:
    def __init__(self, folder, case, max_speed):
        self.case = case
        self.speed = case["u_ref"]
        self.speed_input = self.speed / max_speed
        self.lengths = np.array([case["l_ref"], case["cross_ref"], case["cross_ref"]])
        folder = Path(folder)
        self.wall_path = folder / "stencil-wall.raw"
        self.wall_faces = None
        self.cells = np.memmap(folder / "stencil-cells.raw", dtype="<f8", mode="r").reshape(-1, 9)
        self.faces = np.memmap(folder / "stencil-faces.raw", dtype="<f8", mode="r").reshape(-1, 20)
        self.patches = np.memmap(folder / "stencil-patches.raw", dtype="<f8", mode="r").reshape(-1, 11)
        self.owner = np.concatenate((self.faces[:, 0], self.patches[:, 0])).astype(np.int32)
        self.neighbour = self.faces[:, 1].astype(np.int32)
        incident = np.concatenate((self.owner, self.neighbour))
        if incident.min() < 0 or incident.max() >= len(self.cells):
            raise ValueError(f"Stencil cell IDs out of range in {folder}")
        self.order = np.argsort(incident, kind="stable").astype(np.int32)
        self.starts = np.r_[0, np.cumsum(np.bincount(incident, minlength=len(self.cells)))]

    def checkCase(self, closure, molecular_viscosity, selected):
        # ParaView's parametric centers differ from OpenFOAM centroids for some cells.
        if (len(self.cells) != len(closure.values) or
                not np.allclose(self.cells[selected, 7] / self.case["rho_ref"],
                                molecular_viscosity + closure.values[selected], rtol=6e-6, atol=1e-9)):
            raise ValueError(f"Exported stencil does not match {self.case['case_id']}")

    def incidence(self, ids):
        starts = self.starts[ids]
        sizes = self.starts[ids + 1] - starts
        rows = np.repeat(np.arange(len(ids)), sizes)
        columns = np.arange(len(rows)) - np.repeat(np.cumsum(sizes)-sizes, sizes)
        sides = self.order[starts[rows]+columns]
        return rows, columns, np.where(sides < len(self.owner), sides, sides-len(self.owner)), sides < len(self.owner)

    def batch(self, selected, device, dtype=torch.float32, *, include_wall=False):
        selected = np.asarray(selected, dtype=np.int64)
        rows, _, face_ids, row_owns = self.incidence(selected)
        wall = face_ids >= len(self.faces)
        wall_rows, wall_ids = rows[wall], face_ids[wall] - len(self.faces)
        if len(wall_ids):
            if not include_wall:
                raise ValueError("Momentum output cells must have only internal faces")
            if self.wall_faces is None:
                self.wall_faces = np.memmap(self.wall_path, dtype="<f8", mode="r").reshape(-1, 7)
            if len(self.wall_faces) != len(self.patches) or not np.all(self.wall_faces[wall_ids, 6] == 1):
                raise ValueError("Wall scoring requires matching fixed-value velocity patches")
        rows, face_ids, row_owns = rows[~wall], face_ids[~wall], row_owns[~wall]
        face_ids, row_faces = np.unique(face_ids, return_inverse=True)
        faces = self.faces[face_ids]
        own_global, nei_global = self.owner[face_ids], self.neighbour[face_ids]
        gradient_cells = np.union1d(selected, np.union1d(own_global, nei_global))
        own, nei = np.searchsorted(gradient_cells, [own_global, nei_global])
        g_rows, g_cols, g_faces, g_owns = self.incidence(gradient_cells)
        internal = g_faces < len(self.faces)
        patch_ids, ghost = np.unique(g_faces[~internal] - len(self.faces), return_inverse=True)
        adjacent = np.empty(len(g_faces), dtype=np.int64)
        face_internal = g_faces[internal]
        adjacent[internal] = np.where(g_owns[internal], self.neighbour[face_internal], self.owner[face_internal])
        input_ids = np.union1d(gradient_cells, adjacent[internal])
        adjacent[internal] = np.searchsorted(input_ids, adjacent[internal])
        adjacent[~internal] = len(input_ids) + ghost
        grad_input_ids = np.searchsorted(input_ids, gradient_cells)

        shape = (len(gradient_cells), g_cols.max()+1)
        g_neighbours = np.broadcast_to(grad_input_ids[:, None], shape).copy()
        g_neighbours[g_rows, g_cols] = adjacent
        g_coeff = np.zeros((*shape, 3))
        g_offset = np.zeros_like(g_coeff)
        internal_faces = self.faces[face_internal]
        patch = self.patches[patch_ids]
        g_coeff[g_rows[internal], g_cols[internal]] = np.where(
            g_owns[internal, None], internal_faces[:, 8:11], internal_faces[:, 11:14])
        g_coeff[g_rows[~internal], g_cols[~internal]] = patch[ghost, 4:7]
        face_centers = np.empty((len(g_faces), 3))
        face_centers[internal] = internal_faces[:, 5:8]
        face_centers[~internal] = patch[ghost, 1:4]
        centers = self.cells[gradient_cells, :3]
        g_offset[g_rows, g_cols] = face_centers - centers[g_rows]
        w = faces[:, 14]
        own_mu, nei_mu = self.cells[[own_global, nei_global], 7]
        inputs = np.column_stack((self.cells[input_ids, :3] / self.lengths, np.full(len(input_ids), self.speed_input)))
        output = np.searchsorted(gradient_cells, selected)
        floats = lambda x: torch.as_tensor(x, dtype=dtype, device=device)
        longs = lambda x: torch.as_tensor(x, dtype=torch.long, device=device)
        wall_args = ()
        if len(wall_ids):
            coefficients = self.wall_faces[wall_ids, :6].copy()
            coefficients[:, (0, 1, 2, 5)] /= self.cells[selected[wall_rows], 8, None]
            wall_args = (longs(wall_rows), longs(np.searchsorted(patch_ids, wall_ids)), floats(coefficients))
        return StencilBatch(
            floats(inputs), floats(self.cells[input_ids, 3:7]), floats(centers[output]), longs(grad_input_ids),
            longs(g_neighbours), floats(g_coeff), floats(g_offset), floats(patch[:, 7:11]),
            longs(own), longs(nei), floats(faces[:, None, 5:8] - centers[np.stack((own, nei), axis=1)]),
            floats(faces[:, 2:5]), floats(w), floats(faces[:, 15]), floats(faces[:, 16:19]),
            floats(faces[:, 19]), floats(np.column_stack((w*own_mu + (1-w)*nei_mu, own_mu, nei_mu))),
            longs(rows), longs(row_faces), floats(np.where(row_owns, 1, -1) / self.cells[selected[rows], 8]),
            longs(output), self.speed, self.case["rho_ref"], *wall_args,
        )


class CFDMomentumBatch(tuple):
    def prepareInputs(self, model):
        self.prepared = tuple(
            tuple(model.prepareInputs(part) for part in batch.inputs.split(MOMENTUM_CHUNK_ROWS))
            for batch in self
        )
        return self

    def to(self, device):
        return CFDMomentumBatch(
            StencilBatch(**{key: value.to(device) if isinstance(value, torch.Tensor) else value
                            for key, value in vars(batch).items()})
            for batch in self
        )

    def cellCenters(self, coordinate_lengths):
        return torch.cat([batch.centers for batch in self])


def cfdMomentumResidual(model, batches, *, global_only=False):
    residuals = []
    prepared = getattr(batches, "prepared", None)
    for index, batch in enumerate(batches):
        parts = batch.inputs.split(MOMENTUM_CHUNK_ROWS)
        if prepared is not None and not global_only and not torch.is_grad_enabled():
            fields = torch.cat([model(part, prepared=features) for part, features in zip(parts, prepared[index])])
        else:
            fields = torch.cat([model(part, global_only=True) if global_only else model(part) for part in parts])
        speed = batch.speed
        fields = fields * fields.new_tensor((speed, speed, speed, speed**2))
        advection, pressure, laplacian, stress, mass = batch.terms(fields)
        length, cross = model.coordinate_lengths
        momentum = (advection + pressure - laplacian - stress) * fields.new_tensor((length, cross, cross))
        residuals.append(torch.cat((momentum / (batch.density * speed**2),
                                    mass * (length / (batch.density * speed))), dim=1))
    return torch.cat(residuals)
