from dataclasses import dataclass
from itertools import compress, islice

import numpy as np
import torch

from boundaries import _faceGeometry, _faceVertices, _meshList, _meshPoints, _openFoam, _patches, faceScalarAverage, molecularViscosity


REGION_NAMES = ("fin_within_1mm", "fin_1mm_to_10cm", "near_body", "wake_core", "outer")


def _wallTriangles(case):
    directory = case["path"].parent
    mesh = directory / "constant/polyMesh"
    conditions = _patches(directory / "0/U")
    patches = _patches(mesh / "boundary")
    ranges = sorted((int(patch["startFace"]), int(patch["nFaces"]))
                    for name, patch in patches.items()
                    if patch.get("type") == "wall" and int(patch.get("nFaces", 0)) > 0
                    and conditions.get(name, {}).get("type") in {"noSlip", "fixedValue", "movingWallVelocity"})
    if not ranges:
        raise ValueError(f"Regional collocation requires body wall faces in {directory}")
    points = _meshPoints(mesh)
    triangles = []
    with _openFoam(mesh / "faces") as stream:
        count = _meshList(stream)
        position = 0
        for start, size in ranges:
            if start < position or start + size > count:
                raise ValueError(f"Invalid wall face range in {directory}")
            for line in islice(stream, start - position, start + size - position):
                vertices = points[_faceVertices(line)]
                if len(vertices) == 3:
                    triangles.append(vertices[None, :])
                else:
                    center = np.broadcast_to(vertices.mean(axis=0), vertices.shape)
                    triangles.append(np.stack((center, vertices, np.roll(vertices, -1, axis=0)), axis=1))
            position = start + size
    return np.concatenate(triangles)


def _rowDot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _triangleDistanceSquared(points, triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, points - a
    normal = np.cross(ab, ac)
    area_squared = _rowDot(normal, normal)
    u = _rowDot(np.cross(ap, ac), normal) / area_squared
    v = _rowDot(np.cross(ab, ap), normal) / area_squared
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    squared = _rowDot(ap, normal) ** 2 / area_squared
    edge_distance = np.full(len(points), np.inf)
    for start, edge in ((a, ab), (a, ac), (b, c - b)):
        offset = points - start
        position = np.clip(_rowDot(offset, edge) / _rowDot(edge, edge), 0, 1)
        delta = offset - position[:, None] * edge
        edge_distance = np.minimum(edge_distance, _rowDot(delta, delta))
    return np.where(inside, squared, edge_distance)


def _nearWallDistance(points, triangles, cutoff):
    """Compute exact surface distances up to the cutoff used to assign regions."""
    from scipy.spatial import cKDTree

    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    triangles = triangles[_rowDot(normal, normal) > 0]
    if not len(triangles):
        raise ValueError("Body wall has no nondegenerate triangles")
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    search_radius = cutoff + radii.max()
    tree = cKDTree(centers)
    result = np.full(len(points), np.inf)
    for start in range(0, len(points), 64):
        chunk = points[start:start + 64]
        candidates = tree.query_ball_point(chunk, search_radius)
        rows = np.repeat(np.arange(len(chunk)), [len(ids) for ids in candidates])
        cols = np.concatenate(candidates).astype(np.intp)
        delta = chunk[rows] - centers[cols]
        close = _rowDot(delta, delta) <= (cutoff + radii[cols]) ** 2
        rows, cols = rows[close], cols[close]
        distances = _triangleDistanceSquared(chunk[rows], triangles[cols])
        np.minimum.at(result[start:start + len(chunk)], rows, distances)
    return np.sqrt(result)


def _cellRegions(case, centers):
    distance = _nearWallDistance(centers, _wallTriangles(case), .10)
    x, y, z = centers.T
    near = distance <= .10
    fin = (x >= 3.0) & (x <= case["wake_start_x"]) & near
    thin = distance <= .001
    wake = (x >= case["wake_start_x"]) & ~near & (np.abs(y + .15) <= .55) & (np.abs(z) <= .35)
    masks = (fin & thin, fin & ~thin, near & ~fin, wake, ~(near | wake))
    return [torch.from_numpy(np.flatnonzero(mask)) for mask in masks]


def _meshLabels(mesh, name):
    with _openFoam(mesh / name) as stream:
        count = _meshList(stream)
        return np.fromstring(stream.read().decode(), dtype=np.int64, sep=" ", count=count)


def _meshNut(points, closure):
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

    def cellCenters(self, coordinate_lengths):
        """Return physical cell centroids in residual row order."""
        length, cross = coordinate_lengths
        face_centers = self.inputs[self.faces, :3] * self.inputs.new_tensor((length, cross, cross))
        counts = torch.bincount(self.cells, minlength=self.count)
        origins = face_centers.new_zeros((self.count, 3)).index_add_(0, self.cells, face_centers)
        origins /= counts[:, None]
        offsets = face_centers - origins[self.cells]
        fractions = (offsets * self.area_over_volume).sum(dim=1) / 3
        shifts = origins.new_zeros(origins.shape).index_add_(
            0, self.cells, 0.75 * offsets * fractions[:, None],
        )
        return origins + shifts


def _casePool(case, closure, max_speed, pool_size, generator):
    directory = case["path"].parent
    mesh = directory / "constant/polyMesh"
    nu = molecularViscosity(case)
    points = _meshPoints(mesh)
    nut = _meshNut(points, closure)
    owner = _meshLabels(mesh, "owner")
    neighbour = _meshLabels(mesh, "neighbour")

    interior = np.ones(owner.max() + 1, dtype=bool)
    interior[owner[len(neighbour):]] = False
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
    with _openFoam(mesh / "faces") as stream:
        if _meshList(stream) != len(owner):
            raise ValueError(f"Face and owner counts differ in {directory}")
        for i, line in enumerate(compress(stream, selected_faces)):
            indices = _faceVertices(line)
            vertices = points[indices]
            geometry[i] = _faceGeometry(vertices)
            values = nut[indices]
            viscosity[i] = nu + faceScalarAverage(vertices, values, geometry[i, 3:6])

    owners = owner_ids[selected_faces]
    neighbours = neighbour_ids[selected_faces]
    face_ids = np.arange(face_count)
    cells = np.concatenate((owners[owners >= 0], neighbours[neighbours >= 0]))
    faces = np.concatenate((face_ids[owners >= 0], face_ids[neighbours >= 0]))
    signs = np.concatenate((np.ones((owners >= 0).sum()), -np.ones((neighbours >= 0).sum())))
    complete = np.ones(len(selected), dtype=bool)
    complete[cells[~np.isfinite(viscosity[faces])]] = False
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
                 region_quotas=None):
        self.model = model
        self.pde_residual = pde_residual
        self.refresh = refresh
        self.device = device
        self.last_refresh = None
        self.region_quotas = None
        if region_quotas is not None:
            if set(region_quotas) != set(REGION_NAMES):
                raise ValueError(f"Collocation quotas must specify the regions {REGION_NAMES}")
            self.region_quotas = tuple(region_quotas[name] for name in REGION_NAMES)
            if (any(not isinstance(quota, int) or quota < 0 for quota in self.region_quotas)
                    or not sum(self.region_quotas)):
                raise ValueError("Collocation quotas must be nonnegative integers with a positive sum")
        generator = np.random.default_rng(seed)
        max_speed = max(case["u_ref"] for case in cases)
        self.pools = [
            _casePool(case, eddy_viscosity[case["case_id"]], max_speed, pool_size, generator)
            for case in cases
        ]
        self.probabilities = [None] * len(self.pools)
        if self.region_quotas is not None:
            self.regions = []
            self.region_probabilities = [None] * len(self.pools)
            for i, case in enumerate(cases):
                selections = [()] * len(self.pools)
                selections[i] = torch.arange(len(self.pools[i][3]) - 1)
                centers = self.batch(selections, device="cpu").cellCenters(model.coordinate_lengths)
                regions = _cellRegions(case, centers.double().numpy())
                self.regions.append(regions)
                counts = ", ".join(f"{name}={len(cells)}" for name, cells in zip(REGION_NAMES, regions))
                print(f"Momentum regions {case['case_id']}: {counts}", flush=True)

    def batch(self, selections, *, device=None):
        device = self.device if device is None else device
        inputs, viscosity, density, faces, cells, weights = [], [], [], [], [], []
        face_offset = cell_offset = 0
        for pool, selected in zip(self.pools, selections):
            if not len(selected):
                continue
            xyzs, nu_eff, face_ids, offsets, area_over_volume, rho = pool
            start, end = offsets[selected], offsets[selected + 1]
            local = torch.arange(int((end - start).max()))
            rows = (start[:, None] + local)[local < (end - start)[:, None]]
            unique_faces, inverse = face_ids[rows].unique(return_inverse=True)
            inputs.append(xyzs[unique_faces])
            viscosity.append(nu_eff[unique_faces])
            density.append(torch.full_like(viscosity[-1], rho))
            faces.append(inverse + face_offset)
            cells.append(torch.arange(len(selected)).repeat_interleave(end - start) + cell_offset)
            weights.append(area_over_volume[rows])
            face_offset += len(unique_faces)
            cell_offset += len(selected)
        tensors = [torch.cat(parts).to(device) for parts in (inputs, viscosity, density, faces, cells, weights)]
        return MomentumBatch(*tensors, cell_offset)

    def _caseBatches(self, index):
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
            for batch in self._caseBatches(index):
                centers.append(batch.cellCenters(self.model.coordinate_lengths).cpu())
                residuals.append(self.pde_residual(self.model, batch).detach().cpu())
        return torch.cat(centers), torch.cat(residuals)

    def _refreshProbabilities(self):
        for i in range(len(self.pools)):
            scores = []
            for batch in self._caseBatches(i):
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

    def _sampleRegions(self, index, count):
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
                selections.append(indices[torch.multinomial(probs, take, replacement=False)])
        chosen = torch.cat(selections) if selections else torch.empty(0, dtype=torch.long)
        if len(chosen) < count:
            remaining = self.probabilities[index].clone()
            remaining[chosen] = 0
            extra = torch.multinomial(remaining, count - len(chosen), replacement=False)
            chosen = torch.cat((chosen, extra))
        return chosen

    def getRefresh(self, n, epoch):
        if n < len(self.pools):
            raise ValueError("Momentum batches need at least one cell per CFD case")
        if self.last_refresh is None or epoch - self.last_refresh >= self.refresh:
            self._refreshProbabilities()
            self.last_refresh = epoch
        quota, extra = divmod(n, len(self.pools))
        if self.region_quotas is not None:
            return self.batch([self._sampleRegions(i, quota + (i < extra)) for i in range(len(self.pools))])
        return self.batch([
            torch.multinomial(probs, quota + (i < extra), replacement=True)
            for i, probs in enumerate(self.probabilities)
        ])
