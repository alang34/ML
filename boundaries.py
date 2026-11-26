import gzip
from itertools import islice
import re

import numpy as np
import torch


def _openFoam(path):
    if path.is_file():
        return path.open("rb")
    return gzip.open(path.with_suffix(path.suffix + ".gz"), "rb")


def _patches(path):
    with _openFoam(path) as stream:
        contents = stream.read().decode()
    contents = re.sub(r"/\*.*?\*/|//[^\n]*", "", contents, flags=re.S)
    return {
        name.strip('"'): dict(re.findall(r"\b(\w+)\s+([^;]+);", body))
        for name, body in re.findall(r'([^\s{}]+)\s*\{([^{}]*)\}', contents)
    }


def _meshList(stream):
    header = []
    for line in stream:
        if line.strip() == b"}":
            break
        header.append(line)
    if not re.search(rb"\bformat\s+ascii\s*;", b"".join(header)):
        raise ValueError("Boundary sampling requires ASCII OpenFOAM mesh lists")
    count = int(next(line for line in stream if line.strip()).strip())
    if next(line for line in stream if line.strip()).strip() != b"(":
        raise ValueError("Expected an OpenFOAM mesh list")
    return count


def _faceGeometry(vertices):
    origin = vertices.mean(axis=0)
    offsets = vertices - origin
    following = np.roll(offsets, -1, axis=0)
    triangles = 0.5 * np.cross(offsets, following)
    area_vector = triangles.sum(axis=0)
    area = np.linalg.norm(area_vector)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Boundary face has invalid area")
    normal = area_vector / area
    weights = triangles @ normal
    center = origin + (weights @ (offsets + following)) / (3 * area)
    return np.r_[center, normal, area]


def faceScalarAverage(vertices, values, normal):
    offsets = vertices - vertices.mean(axis=0)
    triangles = np.cross(offsets, np.roll(offsets, -1, axis=0))
    weights = triangles @ normal
    triangle_values = (values.mean() + values + np.roll(values, -1)) / 3
    return np.average(triangle_values, weights=weights)


def molecularViscosity(case):
    transport = (case["path"].parent / "constant/transportProperties").read_text()
    return float(re.search(r"\bnu\s+(?:nu\s+)?\[[^\]]+\]\s+([^;]+);", transport)[1])


def _wallPointNut(points, faces, exported):
    point_ids = np.unique(np.concatenate(faces))
    values = np.full(len(point_ids), np.nan)
    if exported is not None:
        from scipy.spatial import cKDTree

        valid = exported[np.isfinite(exported).all(axis=1) & (exported[:, 3] >= 0)]
        if len(valid):
            xyz = points[point_ids]
            _, closest = cKDTree(valid[:, :3]).query(xyz)
            matched = np.isclose(xyz, valid[closest, :3], rtol=6e-6, atol=6e-7).all(axis=1)
            values[matched] = valid[closest[matched], 3]
    return point_ids, values


def _meshPoints(mesh):
    with _openFoam(mesh / "points") as stream:
        count = _meshList(stream)
        rows = b"".join(islice(stream, count)).translate(None, b"()")
        return np.fromstring(rows.decode(), sep=" ").reshape(count, 3)


def _faceVertices(line):
    count, labels = line.split(b"(", 1)
    vertices = np.fromstring(labels.split(b")", 1)[0].decode(), dtype=np.int64, sep=" ")
    if len(vertices) != int(count):
        raise ValueError("Invalid vertex list in OpenFOAM face")
    return vertices


def _meshGeometry(mesh, patches, wall_viscosity=None):
    points = _meshPoints(mesh)
    with _openFoam(mesh / "faces") as stream:
        count = _meshList(stream)
        index = 0
        for name, start, size, group, target in sorted(patches, key=lambda patch: patch[1]):
            if start < index or start + size > count:
                raise ValueError(f"Invalid face range for {name}")
            faces = islice(stream, start - index, start - index + size)
            measure_wall = group == "wall" and wall_viscosity is not None
            geometry = np.empty((size, 7 + measure_wall))
            if measure_wall:
                faces = [_faceVertices(line) for line in faces]
                if len(faces) != size:
                    raise ValueError(f"Incomplete wall patch {name}")
                point_ids, nut = _wallPointNut(points, faces, wall_viscosity.get(name))
                for i, face in enumerate(faces):
                    vertices = points[face]
                    geometry[i, :7] = _faceGeometry(vertices)
                    values = nut[np.searchsorted(point_ids, face)]
                    geometry[i, 7] = faceScalarAverage(vertices, values, geometry[i, 3:6])
            else:
                for i in range(size):
                    geometry[i] = _faceGeometry(points[_faceVertices(next(faces))])
            index = start + size
            yield group, target, geometry


class VelocityBoundaries:
    """Equal weight per case and condition, with area-weighted faces in each group."""

    def __init__(self, cases, batch_size, seed, device, *, wall_viscosity=None):
        if batch_size <= 0:
            raise ValueError("Boundary sample size must be positive")
        self.batch_size = batch_size
        self.device = device
        self.generator = torch.Generator().manual_seed(seed)
        self.groups = []
        self.force_surfaces = []
        max_speed = max(case["u_ref"] for case in cases)
        for case in cases:
            directory = case["path"].parent
            mesh = directory / "constant/polyMesh"
            conditions = _patches(directory / "0/U")
            patches = []
            for name, patch in _patches(mesh / "boundary").items():
                if "nFaces" not in patch or int(patch["nFaces"]) == 0:
                    continue
                condition = conditions.get(name)
                if condition is None:
                    raise ValueError(f"Missing velocity condition for {directory.name}/{name}")
                kind = condition["type"]
                is_wall = patch["type"] == "wall"
                if kind in {"slip", "symmetry", "symmetryPlane"}:
                    group, target = "slip", np.zeros(3)
                elif kind == "noSlip":
                    group, target = "wall", np.zeros(3)
                elif kind in {"fixedValue", "movingWallVelocity"}:
                    value = re.fullmatch(r"uniform\s*\(([^()]+)\)", condition.get("value", ""))
                    if value is None:
                        raise ValueError(f"Expected uniform velocity for {directory.name}/{name}")
                    target = np.fromstring(value[1], sep=" ")
                    if target.shape != (3,) or not np.isfinite(target).all():
                        raise ValueError(f"Invalid velocity for {directory.name}/{name}")
                    group = "wall" if is_wall else "fixed"
                elif is_wall:
                    raise ValueError(f"Unsupported wall velocity condition {kind} at {directory.name}/{name}")
                else:
                    continue
                patches.append((name, int(patch["startFace"]), int(patch["nFaces"]), group, target))
            grouped = {}
            wall_nut = []
            lengths = np.array([case["l_ref"], case["cross_ref"], case["cross_ref"]])
            speed = case["u_ref"]
            patch_nut = None if wall_viscosity is None else wall_viscosity.get(case["case_id"], {})
            for group, target, geometry in _meshGeometry(mesh, patches, patch_nut):
                center, normal, area = geometry[:, :3], geometry[:, 3:6], geometry[:, 6:7]
                if geometry.shape[1] == 8:
                    wall_nut.append(geometry[:, 7])
                conditioning = np.full_like(area, speed / max_speed)
                rows = np.column_stack((center / lengths, conditioning, normal,
                                        np.broadcast_to(target / speed, center.shape), area))
                grouped.setdefault(group, []).append(rows)
            if not grouped:
                raise ValueError(f"No supported velocity boundaries in {directory}")
            for group, rows in grouped.items():
                faces = torch.as_tensor(np.concatenate(rows), dtype=torch.float32)
                cumulative_area = faces[:, -1].double().cumsum(dim=0)
                self.groups.append((group, faces, cumulative_area))
                if group == "wall" and wall_nut:
                    nut = torch.from_numpy(np.concatenate(wall_nut)).float()
                    missing = int(nut.isnan().sum())
                    viscosity = molecularViscosity(case) + nut.nan_to_num(nan=0.0)
                    self.force_surfaces.append((case, faces, cumulative_area, viscosity, missing))
            summary = ", ".join(f"{group}={sum(len(r) for r in rows):,}" for group, rows in grouped.items())
            print(f"Velocity boundaries for {directory.name}: {summary}")

    def sample(self):
        batch = []
        for group, faces, cumulative_area in self.groups:
            draws = torch.rand(self.batch_size, dtype=torch.float64, generator=self.generator)
            indices = torch.searchsorted(cumulative_area, cumulative_area[-1] * draws)
            batch.append((group, faces[indices].to(self.device)))
        return batch

    @staticmethod
    def loss(model, batch):
        sizes = [len(faces) for _, faces in batch]
        predictions = model(torch.cat([faces[:, :4] for _, faces in batch]))[:, :3]
        losses = []
        for (group, faces), prediction in zip(batch, predictions.split(sizes)):
            error = prediction - faces[:, 7:10]
            if group == "slip":
                error = (error * faces[:, 4:7]).sum(dim=1)
                losses.append(error.square().mean())
            else:
                losses.append(error.square().sum(dim=1).mean())
        return torch.stack(losses).mean()
