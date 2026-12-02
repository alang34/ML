from dataclasses import dataclass
import gzip
from itertools import islice
import re

import numpy as np
import torch

def insideCylinder(points, cylinder):
    x_min, x_max, radius = cylinder
    x, y, z = points.T[:3]
    return (x >= x_min) & (x <= x_max) & (y * y + z * z <= radius * radius)

def openFoam(path):
    if path.is_file():
        return path.open("rb")
    return gzip.open(path.with_suffix(path.suffix + ".gz"), "rb")

def readPatches(path):
    with openFoam(path) as stream:
        contents = stream.read().decode()
    contents = re.sub(r"/\*.*?\*/|//[^\n]*", "", contents, flags=re.S)
    return {
        name.strip('"'): dict(re.findall(r"\b(\w+)\s+([^;]+);", body))
        for name, body in re.findall(r'([^\s{}]+)\s*\{([^{}]*)\}', contents)
    }

def meshList(stream):
    header = []
    for line in stream:
        if line.strip() == b"}":
            break
        header.append(line)
    if not re.search(rb"\bformat\s+ascii\s*;", b"".join(header)):
        raise ValueError("Boundary sampling requires ASCII OpenFOAM mesh lists")
    count = int(next(line for line in stream if line.strip() and not line.lstrip().startswith(b"//")))
    if next(line for line in stream if line.strip()).strip() != b"(":
        raise ValueError("Expected an OpenFOAM mesh list")
    return count

def faceGeometry(vertices):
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

def wallPointNut(points, faces, exported):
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

@dataclass(frozen=True)
class WallFaceViscosity:
    ids: np.ndarray
    values: np.ndarray

def meshPoints(mesh):
    with openFoam(mesh / "points") as stream:
        count = meshList(stream)
        rows = b"".join(islice(stream, count)).translate(None, b"()")
        return np.fromstring(rows.decode(), sep=" ").reshape(count, 3)

def faceVertices(line):
    count, labels = line.split(b"(", 1)
    vertices = np.fromstring(labels.split(b")", 1)[0].decode(), dtype=np.int64, sep=" ")
    if len(vertices) != int(count):
        raise ValueError("Invalid vertex list in OpenFOAM face")
    return vertices

def meshGeometry(mesh, patches, wall_viscosity=None):
    points = meshPoints(mesh)
    with openFoam(mesh / "faces") as stream:
        count = meshList(stream)
        index = 0
        for name, start, size, group, target in sorted(patches, key=lambda patch: patch[1]):
            if start < index or start + size > count:
                raise ValueError(f"Invalid face range for {name}")
            faces = islice(stream, start - index, start - index + size)
            measure_wall = group == "wall" and wall_viscosity is not None
            geometry = np.empty((size, 7 + measure_wall))
            exported = wall_viscosity.get(name) if measure_wall else None
            if isinstance(exported, WallFaceViscosity):
                if not np.array_equal(exported.ids, np.arange(start, start + size)):
                    raise ValueError(f"Wall face IDs differ from the OpenFOAM mesh on {name}")
                for i in range(size):
                    geometry[i, :7] = faceGeometry(points[faceVertices(next(faces))])
                geometry[:, 7] = exported.values
            elif measure_wall:
                faces = [faceVertices(line) for line in faces]
                if len(faces) != size:
                    raise ValueError(f"Incomplete wall patch {name}")
                point_ids, nut = wallPointNut(points, faces, exported)
                for i, face in enumerate(faces):
                    vertices = points[face]
                    geometry[i, :7] = faceGeometry(vertices)
                    values = nut[np.searchsorted(point_ids, face)]
                    geometry[i, 7] = faceScalarAverage(vertices, values, geometry[i, 3:6])
            else:
                for i in range(size):
                    geometry[i] = faceGeometry(points[faceVertices(next(faces))])
            index = start + size
            yield group, target, geometry

class VelocityBoundaries:
    """Equal weight per case and condition, with area-weighted faces in each group."""

    def __init__(self, cases, batch_size, seed, device, *, wall_viscosity=None,
                 wall_only=False, training_cylinder=None):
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
            conditions = readPatches(directory / "0/U")
            patches = []
            for name, patch in readPatches(mesh / "boundary").items():
                if "nFaces" not in patch or int(patch["nFaces"]) == 0:
                    continue
                if wall_only and patch["type"] != "wall":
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
                if wall_only and group != "wall":
                    continue
                patches.append((name, int(patch["startFace"]), int(patch["nFaces"]), group, target))
            grouped = {}
            wall_nut = []
            lengths = np.array([case["l_ref"], case["cross_ref"], case["cross_ref"]])
            speed = case["u_ref"]
            patch_nut = None if wall_viscosity is None else wall_viscosity.get(case["case_id"], {})
            for group, target, geometry in meshGeometry(mesh, patches, patch_nut):
                center, normal, area = geometry[:, :3], geometry[:, 3:6], geometry[:, 6:7]
                if training_cylinder is not None and not insideCylinder(center, training_cylinder).all():
                    raise ValueError(f"Training cylinder must cover the {directory.name} body wall")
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
    def loss(model, batch, *, correction_target=False):
        from config import params

        sizes = [len(faces) for _, faces in batch]
        points = torch.cat([faces[:, :4] for _, faces in batch])
        auxiliary = []
        if correction_target:
            global_prediction, correction, _ = model(points, return_correction=True)
            prescribed = torch.cat([faces[:, 7:10] for _, faces in batch])
            target = prescribed - global_prediction[:, :3]
            errors = correction - target
            correction_errors = (correction - target.detach()).split(sizes)
        else:
            errors = model(points)[:, :3] - torch.cat([faces[:, 7:10] for _, faces in batch])
        losses = []
        for index, ((group, faces), error) in enumerate(zip(batch, errors.split(sizes))):
            if group == "slip":
                error = (error * faces[:, 4:7]).sum(dim=1)
                losses.append(error.square().mean())
            elif group == "wall":
                normals = faces[:, 4:7]
                losses.append(VelocityBoundaries.wallError(error, normals, params))
                if correction_target:
                    auxiliary.append(VelocityBoundaries.wallError(correction_errors[index], normals, params))
            else:
                losses.append(error.square().sum(dim=1).mean())
        joint = torch.stack(losses).mean()
        if correction_target:
            return joint, torch.stack(auxiliary).mean() if auxiliary else None
        return joint

    @staticmethod
    def wallError(error, normals, params):
        normal = (error * normals).sum(dim=1)
        tangent = error - normal[:, None] * normals
        return (params.WALL_NORMAL_LOSS_WEIGHT * normal.square().mean()
                + params.WALL_TANGENTIAL_LOSS_WEIGHT * tangent.square().sum(dim=1).mean())

class WallPressureSupervision:
    def __init__(self, cases, samples_per_case, seed, device, *, training_cylinder=None):
        import pandas as pd

        if samples_per_case < 2:
            raise ValueError("Wall pressure supervision requires at least two samples per case")
        self.samples_per_case = samples_per_case
        self.seed = seed
        self.device = device
        self.surfaces = []
        max_speed = max(case["u_ref"] for case in cases)
        for case in cases:
            path = case["wall_path"]
            columns = ["Points_0", "Points_1", "Points_2", "p", "area"]
            wall = pd.read_csv(path, usecols=["face_id", *columns])
            values = wall[columns].to_numpy()
            if (not len(values) or not wall["face_id"].is_unique or not np.isfinite(values).all()
                    or (values[:, 4] <= 0).any()):
                raise ValueError(f"{path} requires unique wall faces, finite pressure, and positive area")
            centers, pressure, area = values[:, :3], values[:, 3], values[:, 4]
            if training_cylinder is not None and not insideCylinder(centers, training_cylinder).all():
                raise ValueError(f"Training cylinder must cover the wall pressure faces in {path}")
            lengths = [case["l_ref"], case["cross_ref"], case["cross_ref"]]
            speed = case["u_ref"]
            inputs = np.column_stack((centers / lengths, np.full(len(centers), speed / max_speed)))
            cp_scale = 2 / case["rho_ref"]
            targets = pressure * (cp_scale / speed ** 2)
            self.surfaces.append((torch.from_numpy(inputs).float(), torch.from_numpy(targets).float(),
                                  torch.from_numpy(area.cumsum()), cp_scale))
            print(f"Wall pressure {case['case_id']}: {samples_per_case} draws over {len(wall):,} faces")

    def loss(self, model, epoch):
        generator = torch.Generator().manual_seed(self.seed + epoch)
        inputs, targets, scales = [], [], []
        for points, pressure, cumulative_area, cp_scale in self.surfaces:
            draws = torch.rand(self.samples_per_case, dtype=cumulative_area.dtype,
                               generator=generator) * cumulative_area[-1]
            indices = torch.searchsorted(cumulative_area, draws)
            inputs.append(points[indices])
            targets.append(pressure[indices])
            scales.append(cp_scale)
        points = torch.cat(inputs).to(self.device)
        prediction = (model(points, pressure_only=True) if getattr(model, "wall_geometry", None) is not None
                      else model(points)[:, 3])
        prediction = prediction.reshape(len(self.surfaces), self.samples_per_case)
        error = prediction * prediction.new_tensor(scales)[:, None] - torch.stack(targets).to(self.device)
        return (error - error.mean(dim=1, keepdim=True)).square().mean()
