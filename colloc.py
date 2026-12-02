from dataclasses import dataclass
from itertools import compress, islice
from typing import Optional

import numpy as np
import torch

from boundaries import (
    faceGeometry, faceVertices, meshList, meshPoints, openFoam, readPatches,
    faceScalarAverage, insideCylinder, molecularViscosity,
)

REGION_NAMES = ("fin_within_1mm", "fin_1mm_to_10cm", "near_body", "wake_core", "outer")

def wallTriangles(case):
    if "wall_stl" in case:
        path = case["wall_stl"]
        records = np.memmap(path, mode="r", offset=84,
                            dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("tag", "<u2")])
        return records["vertices"].astype(np.float64) * case["stl_scale"]
    directory = case["path"].parent
    mesh = directory / "constant/polyMesh"
    conditions = readPatches(directory / "0/U")
    patches = readPatches(mesh / "boundary")
    ranges = sorted((int(patch["startFace"]), int(patch["nFaces"]))
                    for name, patch in patches.items()
                    if patch.get("type") == "wall" and int(patch.get("nFaces", 0)) > 0
                    and conditions.get(name, {}).get("type") in {"noSlip", "fixedValue", "movingWallVelocity"})
    if not ranges:
        raise ValueError(f"Regional collocation requires body wall faces in {directory}")
    points = meshPoints(mesh)
    triangles = []
    with openFoam(mesh / "faces") as stream:
        count = meshList(stream)
        position = 0
        for start, size in ranges:
            if start < position or start + size > count:
                raise ValueError(f"Invalid wall face range in {directory}")
            for line in islice(stream, start - position, start + size - position):
                vertices = points[faceVertices(line)]
                if len(vertices) == 3:
                    triangles.append(vertices[None, :])
                else:
                    center = np.broadcast_to(vertices.mean(axis=0), vertices.shape)
                    triangles.append(np.stack((center, vertices, np.roll(vertices, -1, axis=0)), axis=1))
            position = start + size
    return np.concatenate(triangles)

def rowDot(a, b):
    return np.einsum("ij,ij->i", a, b)

def triangleDistanceSquared(points, triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, points - a
    normal = np.cross(ab, ac)
    area_squared = rowDot(normal, normal)
    u = rowDot(np.cross(ap, ac), normal) / area_squared
    v = rowDot(np.cross(ab, ap), normal) / area_squared
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    squared = rowDot(ap, normal) ** 2 / area_squared
    edge_distance = np.full(len(points), np.inf)
    for start, edge in ((a, ab), (a, ac), (b, c - b)):
        offset = points - start
        position = np.clip(rowDot(offset, edge) / rowDot(edge, edge), 0, 1)
        delta = offset - position[:, None] * edge
        edge_distance = np.minimum(edge_distance, rowDot(delta, delta))
    return np.where(inside, squared, edge_distance)

def averageFaceNormals(centers, area_vectors, radius):
    from scipy.spatial import cKDTree

    areas = np.linalg.norm(area_vectors, axis=1)
    unit = area_vectors / areas[:, None]
    tree = cKDTree(centers)
    result = np.empty_like(unit)
    # Keep dense patches from allocating all neighbor pairs at once.
    for start in range(0, len(centers), 256):
        patch = centers[start:start + 256]
        neighbors = tree.query_ball_point(patch, radius)
        rows = np.repeat(np.arange(len(patch)), [len(ids) for ids in neighbors])
        faces = np.concatenate(neighbors).astype(np.intp)
        delta = centers[faces] - patch[rows]
        radial = np.maximum(1 - rowDot(delta, delta) / radius**2, 0)**3
        # Taper to zero at 45 degrees to preserve fin sides and sharp creases.
        alignment = rowDot(unit[start + rows], unit[faces])
        angular = np.maximum(alignment - np.sqrt(0.5), 0)**3
        weighted = np.zeros_like(patch)
        np.add.at(weighted, rows, (radial * angular * areas[faces])[:, None] * unit[faces])
        result[start:start + len(patch)] = weighted / np.linalg.norm(weighted, axis=1, keepdims=True)
    return result

def nearWallDistance(points, triangles, cutoff, *, return_normals=False, normal_radius=0.0):
    """Compute distances within the cutoff and optionally return oriented face normals."""
    from scipy.spatial import cKDTree

    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    valid = rowDot(normal, normal) > 0
    triangles = triangles[valid]
    if not len(triangles):
        raise ValueError("Body wall has no nondegenerate triangles")
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    short = radii <= 0.03
    long_triangles = triangles[~short]
    lower, upper = long_triangles.min(axis=1), long_triangles.max(axis=1)
    tree = cKDTree(centers[short])
    vertex_tree = cKDTree(triangles.reshape(-1, 3))
    result = np.full(len(points), np.inf)
    if return_normals:
        normal = normal[valid]
        if normal_radius > 0:
            normal = averageFaceNormals(centers, normal, normal_radius)
        else:
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        normals = np.empty_like(points, dtype=float)
        short_ids, long_ids = np.flatnonzero(short), np.flatnonzero(~short)
    small_triangles, small_centers, small_radii = triangles[short], centers[short], radii[short]
    search_cutoff = cutoff * (1 + 16 * np.finfo(float).eps)
    cutoff_squared = search_cutoff**2
    for start in range(0, len(points), 256):
        chunk = points[start:start + 256]
        nearest_vertex, vertex_ids = vertex_tree.query(chunk)
        best = np.minimum(nearest_vertex, search_cutoff) ** 2
        found = nearest_vertex <= search_cutoff
        offset = np.maximum(np.maximum(lower - chunk[:, None], chunk[:, None] - upper), 0)
        rows, cols = np.where(np.einsum("ijk,ijk->ij", offset, offset) <= best[:, None])
        distances = triangleDistanceSquared(chunk[rows], long_triangles[cols])
        found[rows[distances <= cutoff_squared]] = True
        np.minimum.at(best, rows, distances)
        if return_normals:
            # Beyond the cutoff, extend the normal field using the nearest vertex.
            nearest_face = vertex_ids // 3
            closest = distances == best[rows]
            nearest_face[rows[closest]] = long_ids[cols[closest]]
        candidates = tree.query_ball_point(chunk, np.sqrt(best) + 0.03)
        rows = np.repeat(np.arange(len(chunk)), [len(ids) for ids in candidates])
        cols = np.concatenate(candidates).astype(np.intp)
        delta = chunk[rows] - small_centers[cols]
        close = rowDot(delta, delta) <= (np.sqrt(best[rows]) + small_radii[cols]) ** 2
        rows, cols = rows[close], cols[close]
        distances = triangleDistanceSquared(chunk[rows], small_triangles[cols])
        found[rows[distances <= cutoff_squared]] = True
        np.minimum.at(best, rows, distances)
        if return_normals:
            closest = distances == best[rows]
            nearest_face[rows[closest]] = short_ids[cols[closest]]
            normals[start:start + len(chunk)] = normal[nearest_face]
        result[start:start + len(chunk)] = np.where(found, np.minimum(best, cutoff**2), np.inf)
    distance = np.sqrt(result)
    return (distance, normals) if return_normals else distance

def cellRegions(case, centers):
    distance = nearWallDistance(centers, wallTriangles(case), .10)
    x, y, z = centers.T
    near = distance <= .10
    fin = (x >= 3.0) & (x <= case["wake_start_x"]) & near
    thin = distance <= .001
    wake = (x >= case["wake_start_x"]) & ~near & (np.abs(y - case.get("wake_center_y", -.15)) <= .55) & (np.abs(z) <= .35)
    masks = (fin & thin, fin & ~thin, near & ~fin, wake, ~(near | wake))
    return [torch.from_numpy(np.flatnonzero(mask)) for mask in masks]

def meshLabels(mesh, name):
    with openFoam(mesh / name) as stream:
        count = meshList(stream)
        return np.fromstring(stream.read().decode(), dtype=np.int64, sep=" ", count=count)

def faceQuadrature(vertices, lengths, speed):
    if len(vertices) == 3:
        triangles = vertices[None, :, :]
    else:
        center = np.broadcast_to(vertices.mean(axis=0), vertices.shape)
        triangles = np.stack((center, vertices, np.roll(vertices, -1, axis=0)), axis=1)
    a, b, c = triangles.transpose(1, 0, 2)
    area_vectors = np.cross(b - a, c - a)
    face_vector = area_vectors.sum(axis=0)
    weights = (area_vectors @ face_vector) / (face_vector @ face_vector)
    points = (triangles + triangles.mean(axis=1, keepdims=True)) / 2
    positions = points.reshape(-1, 3) / lengths
    return np.column_stack((positions, np.full(len(positions), speed))), np.repeat(weights / 3, 3)

def regionFaceQuadrature(case, pool, vertices, selected_cells):
    inputs = pool[0]
    faces, offsets = pool[2], pool[3]
    rows = cellFaceRows(offsets[selected_cells], offsets[selected_cells + 1] - offsets[selected_cells])
    selected_faces = set(faces[rows].tolist())
    lengths = np.array([case["l_ref"], case["cross_ref"], case["cross_ref"]])
    speed = float(inputs[0, 3])
    positions, weights = [], []
    for index, (face, point) in enumerate(zip(vertices, inputs.numpy())):
        if index in selected_faces:
            samples, fractions = faceQuadrature(face, lengths, speed)
        else:
            samples, fractions = point[None, :], np.ones(1)
        positions.append(samples)
        weights.append(fractions)
    starts = np.r_[0, np.cumsum([len(group) for group in weights])]
    return (torch.from_numpy(np.concatenate(positions)).float(),
            torch.from_numpy(np.concatenate(weights)).float(), torch.from_numpy(starts))

def cellFaceRows(starts, counts):
    local = torch.arange(int(counts.max()))
    return (starts[:, None] + local)[local < counts[:, None]]

@dataclass(frozen=True)
class CellViscosity:
    centers: np.ndarray
    values: np.ndarray

def meshNut(points, closure):
    coordinates = closure[:, :3]
    values = np.full(len(points), np.nan)
    if len(points) == len(closure):
        ordered = np.isclose(points, coordinates, rtol=6e-6, atol=6e-7).all(axis=1)
        values[ordered] = closure[ordered, 3]
    missing = np.isnan(values)
    if missing.any():
        from scipy.spatial import cKDTree

        missing_rows = np.flatnonzero(missing)
        _, indices = cKDTree(coordinates).query(points[missing])
        matched = np.isclose(points[missing], coordinates[indices], rtol=6e-6, atol=6e-7).all(axis=1)
        values[missing_rows[matched]] = closure[indices[matched], 3]
    return values

@dataclass
class MomentumBatch:
    inputs: torch.Tensor
    viscosity: torch.Tensor
    density: torch.Tensor
    faces: torch.Tensor
    cells: torch.Tensor
    area_over_volume: torch.Tensor
    count: int
    centers: Optional[torch.Tensor] = None

    def cellCenters(self, coordinate_lengths):
        """Return physical cell centroids in residual row order."""
        if self.centers is not None:
            return self.centers
        length, cross = coordinate_lengths
        face_centers = self.inputs[self.faces, :3] * self.inputs.new_tensor((length, cross, cross))
        counts = torch.bincount(self.cells, minlength=self.count)
        origins = face_centers.new_zeros((self.count, 3)).index_add_(0, self.cells, face_centers)
        origins /= counts[:, None]
        offsets = face_centers - origins[self.cells]
        fractions = (offsets * self.area_over_volume).sum(dim=1) / 3
        shifts = origins.new_zeros(origins.shape).index_add_(0, self.cells, 0.75 * offsets * fractions[:, None],)
        return origins + shifts

def cropInteriorCells(mesh, interior, owner, neighbour, vertex_inside):
    with openFoam(mesh / "faces") as stream:
        if meshList(stream) != len(owner):
            raise ValueError(f"Face and owner counts differ in {mesh}")
        for start in range(0, len(neighbour), 65536):
            stop = min(start + 65536, len(neighbour))
            rows = list(islice(stream, stop - start))
            sizes = np.fromiter((int(row.partition(b"(")[0]) + 1 for row in rows), dtype=np.int64)
            offsets = np.r_[0, sizes.cumsum()]
            labels = np.fromstring(b"".join(rows).replace(b"(", b" ").replace(b")", b" ").decode(),
                                   dtype=np.int64, sep=" ")
            if len(rows) != stop - start or len(labels) != offsets[-1]:
                raise ValueError(f"Invalid internal face list in {mesh}")
            vertices = vertex_inside[labels]
            vertices[offsets[:-1]] = True
            outside = ~np.logical_and.reduceat(vertices, offsets[:-1])
            interior[owner[start:stop][outside]] = False
            interior[neighbour[start:stop][outside]] = False

def casePool(case, closure, max_speed, pool_size, generator, training_cylinder=None, *,
             face_vertices=None, pool_cell_ids=None):
    directory = case["path"].parent
    mesh = directory / "constant/polyMesh"
    nu = molecularViscosity(case)
    points = meshPoints(mesh)
    owner = meshLabels(mesh, "owner")
    neighbour = meshLabels(mesh, "neighbour")

    interior = np.ones(owner.max() + 1, dtype=bool)
    cell_centered = isinstance(closure, CellViscosity)
    if cell_centered:
        if len(closure.values) != len(interior):
            raise ValueError(f"Cell viscosity count differs from the mesh in {directory}")
    else:
        nut = meshNut(points, closure)
    interior[owner[len(neighbour):]] = False
    if training_cylinder is not None:
        cropInteriorCells(mesh, interior, owner, neighbour, insideCylinder(points, training_cylinder))
    eligible = np.flatnonzero(interior)
    selected = generator.choice(eligible, size=min(pool_size, len(eligible)), replace=False)
    cell_ids = np.full(len(interior), -1)
    cell_ids[selected] = np.arange(len(selected))
    owner_ids = cell_ids[owner[:len(neighbour)]]
    neighbour_ids = cell_ids[neighbour]
    selected_faces = (owner_ids >= 0) | (neighbour_ids >= 0)
    face_count = int(selected_faces.sum())
    geometry = np.empty((face_count, 7))
    viscosity = np.empty(face_count)
    with openFoam(mesh / "faces") as stream:
        if meshList(stream) != len(owner):
            raise ValueError(f"Face and owner counts differ in {directory}")
        for i, line in enumerate(compress(stream, selected_faces)):
            indices = faceVertices(line)
            vertices = points[indices]
            geometry[i] = faceGeometry(vertices)
            if face_vertices is not None:
                face_vertices.append(vertices)
            if not cell_centered:
                viscosity[i] = nu + faceScalarAverage(vertices, nut[indices], geometry[i, 3:6])

    if cell_centered:
        owner_cells = owner[:len(neighbour)][selected_faces]
        neighbour_cells = neighbour[selected_faces]
        centers, normals = geometry[:, :3], geometry[:, 3:6]
        owner_distance = np.abs(np.einsum("ij,ij->i", centers - closure.centers[owner_cells], normals))
        neighbour_distance = np.abs(np.einsum("ij,ij->i", closure.centers[neighbour_cells] - centers, normals))
        distance = owner_distance + neighbour_distance
        fraction = np.divide(owner_distance, distance, out=np.full_like(distance, .5), where=distance > 0)
        viscosity[:] = nu + (1 - fraction) * closure.values[owner_cells] + fraction * closure.values[neighbour_cells]

    owners = owner_ids[selected_faces]
    neighbours = neighbour_ids[selected_faces]
    face_ids = np.arange(face_count)
    cells = np.concatenate((owners[owners >= 0], neighbours[neighbours >= 0]))
    faces = np.concatenate((face_ids[owners >= 0], face_ids[neighbours >= 0]))
    signs = np.concatenate((np.ones((owners >= 0).sum()), -np.ones((neighbours >= 0).sum())))
    complete = np.ones(len(selected), dtype=bool)
    complete[cells[~np.isfinite(viscosity[faces])]] = False
    if pool_cell_ids is not None:
        pool_cell_ids.append(selected[complete])
    use = complete[cells]
    cells, faces, signs = complete.cumsum()[cells[use]] - 1, faces[use], signs[use]
    cell_count = int(complete.sum())
    if not cell_count:
        raise ValueError(f"No interior cells with complete nut data in {directory}")
    order = np.argsort(cells, kind="stable")
    cells, faces, signs = cells[order], faces[order], signs[order]
    areas = geometry[faces, 3:6] * (signs * geometry[faces, 6])[:, None]
    counts = np.bincount(cells, minlength=cell_count)
    if np.any(counts == 0):
        raise ValueError(f"Interior cell without faces in {directory}")
    offsets = np.r_[0, np.cumsum(counts)]
    centers = geometry[:, :3]
    relative_centers = centers[faces] - centers[faces[offsets[:-1]]][cells]
    volume = np.bincount(cells, weights=np.sum(relative_centers * areas, axis=1) / 3)
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError(f"Invalid interior cell volume in {directory}")

    lengths = [case["l_ref"], case["cross_ref"], case["cross_ref"]]
    speed = case["u_ref"] / max_speed
    inputs = np.column_stack((centers / lengths, np.full(face_count, speed)))
    print(f"Momentum mesh {directory.name}: {cell_count:,} cells, {len(np.unique(faces)):,} faces"
          f" ({len(selected) - cell_count:,} cells missing matching nut)", flush=True)
    return (torch.from_numpy(inputs).float(), torch.from_numpy(viscosity).float(),
            torch.from_numpy(faces), torch.from_numpy(offsets),
            torch.from_numpy(areas / volume[cells, None]).float(), case["rho_ref"])

class Collocator:
    momentum_objective = "finite_volume_frozen_sst_v1"

    def __init__(self, cases, eddy_viscosity, model, pde_residual, *, pool_size, refresh, seed, device,
                 region_quotas=None, training_cylinder=None, stencil_dir=None):
        self.model = model
        self.pde_residual = pde_residual
        self.refresh = refresh
        self.device = device
        self.last_refresh = None
        self._fixed_stencil_batches = {}
        self.stencils = None
        self.region_quotas = None
        if region_quotas is not None:
            if set(region_quotas) != set(REGION_NAMES):
                raise ValueError(f"Collocation quotas must specify the regions {REGION_NAMES}")
            self.region_quotas = tuple(region_quotas[name] for name in REGION_NAMES)
            if (any(not isinstance(quota, int) or quota < 0 for quota in self.region_quotas)
                    or not sum(self.region_quotas)):
                raise ValueError("Collocation quotas must be nonnegative integers with a positive sum")
            self.momentum_objective = "finite_volume_frozen_sst_near_wall_quadrature_v3"
        generator = np.random.default_rng(seed)
        max_speed = max(case["u_ref"] for case in cases)
        vertices = ([[] for _ in cases] if self.region_quotas is not None and stencil_dir is None
                    else [None] * len(cases))
        self.pool_cell_ids = [] if stencil_dir is not None else None
        self.pools = [
            casePool(case, eddy_viscosity[case["case_id"]], max_speed, pool_size, generator, training_cylinder,
                     face_vertices=face_vertices, pool_cell_ids=self.pool_cell_ids)
            for case, face_vertices in zip(cases, vertices)
        ]
        self.quadratures = [None] * len(cases)
        self.centers = [None] * len(cases)
        self.probabilities = [None] * len(self.pools)
        if self.region_quotas is not None:
            self.regions = []
            self.region_probabilities = [None] * len(self.pools)
            for i, case in enumerate(cases):
                selections = [()] * len(self.pools)
                selections[i] = torch.arange(len(self.pools[i][3]) - 1)
                centers = self.batch(selections, device="cpu").cellCenters(model.coordinate_lengths)
                regions = cellRegions(case, centers.double().numpy())
                self.regions.append(regions)
                self.centers[i] = centers
                if vertices[i] is not None:
                    near_wall_cells = torch.cat(regions[:3])
                    self.quadratures[i] = regionFaceQuadrature(case, self.pools[i], vertices[i], near_wall_cells)
                counts = ", ".join(f"{name}={len(cells)}" for name, cells in zip(REGION_NAMES, regions))
                print(f"Momentum regions {case['case_id']}: {counts}", flush=True)
        if stencil_dir is not None:
            from pathlib import Path
            from cfdStencil import CFDStencil

            self.stencils = []
            for case, cell_ids in zip(cases, self.pool_cell_ids):
                folder = Path(stencil_dir) / case["path"].parent.name / case.get("time", "1000")
                stencil = CFDStencil(folder, case, max_speed)
                stencil.checkCase(eddy_viscosity[case["case_id"]], molecularViscosity(case), cell_ids)
                self.stencils.append(stencil)
            self.momentum_objective = "cfd_cell_centered_frozen_phi_sst_v1"

    def batch(self, selections, *, device=None):
        device = self.device if device is None else device
        if self.stencils is not None:
            from cfdStencil import CFDMomentumBatch

            return CFDMomentumBatch(stencil.batch(ids[selected], device)
                                    for stencil, ids, selected in zip(self.stencils, self.pool_cell_ids, selections)
                                    if len(selected))
        inputs, viscosity, density, faces, cells, weights, centers = [], [], [], [], [], [], []
        face_offset = cell_offset = 0
        for index, (pool, selected) in enumerate(zip(self.pools, selections)):
            if not len(selected):
                continue
            xyzs, nu_eff, face_ids, offsets, area_over_volume, rho = pool
            start, end = offsets[selected], offsets[selected + 1]
            rows = cellFaceRows(start, end - start)
            unique_faces, inverse = face_ids[rows].unique(return_inverse=True)
            cell_ids = torch.arange(len(selected)).repeat_interleave(end - start) + cell_offset
            face_areas = area_over_volume[rows]
            nu = nu_eff[unique_faces]
            quad = self.quadratures[index]
            if quad is not None:
                xyzs, fractions, quad_offsets = quad
                starts = quad_offsets[unique_faces]
                counts = quad_offsets[unique_faces + 1] - starts
                points = cellFaceRows(starts, counts)
                local_starts = counts.cumsum(0) - counts
                row_counts = counts[inverse]
                inverse = cellFaceRows(local_starts[inverse], row_counts)
                cell_ids = cell_ids.repeat_interleave(row_counts)
                face_areas = face_areas.repeat_interleave(row_counts, dim=0) * fractions[points[inverse], None]
                nu = nu.repeat_interleave(counts)
            else:
                points = unique_faces
            if self.centers[index] is not None:
                centers.append(self.centers[index][selected])
            inputs.append(xyzs[points])
            viscosity.append(nu)
            density.append(torch.full_like(nu, rho))
            faces.append(inverse + face_offset)
            cells.append(cell_ids)
            weights.append(face_areas)
            face_offset += len(points)
            cell_offset += len(selected)
        tensors = [torch.cat(parts).to(device) for parts in (inputs, viscosity, density, faces, cells, weights)]
        cell_centers = torch.cat(centers).to(device) if centers else None
        return MomentumBatch(*tensors, cell_offset, cell_centers)

    def caseBatches(self, index):
        if self.stencils is not None and torch.device(self.device).type == "mps":
            if index not in self._fixed_stencil_batches:
                self._fixed_stencil_batches[index] = tuple(
                    batch.prepareInputs(self.model) for batch in self.buildCaseBatches(index)
                )
            yield from self._fixed_stencil_batches[index]
        else:
            yield from self.buildCaseBatches(index)

    def buildCaseBatches(self, index):
        cell_count = len(self.pools[index][3]) - 1
        for selected in torch.arange(cell_count).split(256):
            selections = [()] * len(self.pools)
            selections[index] = selected
            yield self.batch(selections)

    @torch.no_grad()
    def residualSnapshot(self):
        """Evaluate each fixed collocation cell once for spatial diagnostics."""
        centers, residuals = [], []
        for index in range(len(self.pools)):
            for batch in self.caseBatches(index):
                centers.append(batch.cellCenters(self.model.coordinate_lengths).cpu())
                residuals.append(self.pde_residual(self.model, batch).detach().cpu())
        return torch.cat(centers), torch.cat(residuals)

    def refreshProbabilities(self):
        for i in range(len(self.pools)):
            scores = []
            for batch in self.caseBatches(i):
                with torch.no_grad():
                    residual = self.pde_residual(self.model, batch)
                scores.append(residual[:, :3].abs().sum(dim=1).cpu())
            weights = torch.cat(scores) + 1e-8
            self.probabilities[i] = 0.5 * (weights / weights.sum() + 1.0 / len(weights))
            if self.region_quotas is not None:
                self.region_probabilities[i] = []
                for indices in self.regions[i]:
                    local = weights[indices]
                    self.region_probabilities[i].append(
                        0.5 * (local / local.sum() + 1.0 / len(local)) if len(local) else local
                    )

    def sampleRegions(self, index, count, *, generator=None):
        if count > len(self.probabilities[index]):
            raise ValueError("Regional collocation needs at least as many unique pool cells as requested")
        total = sum(self.region_quotas)
        shares = [divmod(quota * count, total) for quota in self.region_quotas]
        sizes = [whole for whole, _ in shares]
        order = sorted(range(len(shares)), key=lambda i: shares[i][1], reverse=True)
        for i in order[:count - sum(sizes)]:
            sizes[i] += 1

        selections = []
        for size, indices, probs in zip(sizes, self.regions[index], self.region_probabilities[index]):
            take = min(size, len(indices))
            if take:
                selections.append(indices[torch.multinomial(probs, take, replacement=False, generator=generator)])
        chosen = torch.cat(selections) if selections else torch.empty(0, dtype=torch.long)
        if len(chosen) < count:
            remaining = self.probabilities[index].clone()
            remaining[chosen] = 0
            extra = torch.multinomial(remaining, count - len(chosen), replacement=False, generator=generator)
            chosen = torch.cat((chosen, extra))
        return chosen

    def refreshIfDue(self, epoch):
        if self.last_refresh is None or epoch - self.last_refresh >= self.refresh:
            self.refreshProbabilities()
            self.last_refresh = epoch

    def getRefresh(self, n, epoch):
        self.refreshIfDue(epoch)
        return self.batch(self.sampleCells(n))

    def sampleCells(self, n, *, generator=None):
        if n < len(self.pools):
            raise ValueError("Momentum batches need at least one cell per CFD case")
        quota, extra = divmod(n, len(self.pools))
        if self.region_quotas is not None:
            return [self.sampleRegions(i, quota + (i < extra), generator=generator)
                    for i in range(len(self.pools))]
        return [
            torch.multinomial(probs, quota + (i < extra), replacement=True, generator=generator)
            for i, probs in enumerate(self.probabilities)
        ]
