import hashlib
import math

import torch

from losses import deviatoricStrain, velocityGradient

class ForceDiagnostics:
    """Record loads and paired uncertainty on fixed area-weighted wall samples."""

    def __init__(self, surfaces, samples_per_case, epochs, seed, device):
        self.samples_per_case = samples_per_case
        self.case_labels = [f"{case['u_ref']:g} m/s" for case, *_ in surfaces]
        self.force_scale = torch.tensor(
            [0.5 * case["rho_ref"] * case["u_ref"] ** 2 * case["a_ref"] for case, *_ in surfaces],
            dtype=torch.float64,
        )
        self.epochs = torch.empty(epochs, dtype=torch.long)
        self.history = torch.empty((epochs, len(surfaces), 4, 3), dtype=torch.float32)
        self.count = 0
        self.previous = None
        self.signature = None
        self._cached_geometry = None
        self._wall_lookup = None
        if not surfaces or samples_per_case <= 0:
            return

        rng = torch.Generator().manual_seed(seed)
        points, normals, scale, viscosity, density, areas = [], [], [], [], [], []
        fingerprint = hashlib.sha256(b"wall-traction-v1:x-drag,z-lift")
        for case, faces, cumulative, nu_eff, missing in surfaces:
            area = cumulative[-1]
            draws = torch.rand(samples_per_case, generator=rng, dtype=torch.float64) * area
            indices = torch.searchsorted(cumulative, draws)
            points.append(torch.cat((faces[:1, :4], faces[indices, :4])))
            normals.append(faces[indices, 4:7])
            viscosity.append(nu_eff[indices])
            scale.append(case["u_ref"])
            density.append(case["rho_ref"])
            areas.append(area.item())
            fingerprint.update(repr((case["case_id"], case["u_ref"], case["rho_ref"], area.item())).encode())
            for tensor in (points[-1], normals[-1], viscosity[-1]):
                fingerprint.update(tensor.numpy().tobytes())
            print(f"Force samples {case['case_id']}: {samples_per_case} draws over {len(faces):,} wall faces"
                  f" ({missing:,} faces use molecular viscosity)", flush=True)
        self.signature = fingerprint.hexdigest()
        self.inputs = torch.cat(points).to(device)
        self.normals = torch.stack(normals).to(device)
        self.viscosity = torch.stack(viscosity).to(device)
        self.speed = self.inputs.new_tensor(scale)[:, None]
        self.density = self.inputs.new_tensor(density)[:, None]
        self.areas = torch.tensor(areas, dtype=torch.float64)[:, None, None]
        self._identity = torch.eye(3, dtype=self.inputs.dtype, device=self.inputs.device)
        self._mu_speed = self.viscosity * self.density * self.speed

    @torch.no_grad()
    def sampleLoads(self, model):
        geometry = getattr(model, "wall_geometry", None)
        if geometry is not self._cached_geometry:
            self._wall_lookup = geometry.prepareLookup(self.inputs) if geometry is not None else None
            self._cached_geometry = geometry
        with torch.enable_grad():
            inputs = self.inputs.detach().requires_grad_(True)
            prediction = (model(inputs, wall_lookup=self._wall_lookup)
                          if self._wall_lookup is not None else model(inputs))
            gradient = velocityGradient(prediction[:, :3], inputs, model, create_graph=False)
        cases = len(self.case_labels)
        pressure = prediction[:, 3].reshape(cases, -1)
        pressure = (pressure[:, 1:] - pressure[:, :1]) * self.speed.square()
        strain = deviatoricStrain(gradient, self._identity)
        strain = strain.reshape(cases, -1, 3, 3)[:, 1:]
        shear = (strain @ self.normals[..., None]).squeeze(-1) * self._mu_speed[..., None]
        traction = pressure[..., None] * self.normals - shear
        return traction.cpu().double() * self.areas

    def record(self, epoch, model):
        if self.signature is None:
            return
        row = self.history[self.count]
        row.fill_(float("nan"))
        self.epochs[self.count] = epoch
        estimate = self.estimateLoads(model)
        if estimate is not None:
            values, effects = estimate
            row[:, 0] = values
            if self.samples_per_case > 1:
                row[:, 1] = self.halfWidth(effects)
            if self.previous is not None and self.previous[0] < epoch:
                _, last_values, last_effects = self.previous
                row[:, 2] = values - last_values
                if self.samples_per_case > 1:
                    row[:, 3] = self.halfWidth(effects - last_effects)
            self.previous = (epoch, values, effects)
        else:
            self.previous = None
        self.count += 1

    def startStep(self, epoch, model):
        if self.signature is not None and not self.count and self.previous is None:
            estimate = self.estimateLoads(model)
            if estimate is not None:
                self.previous = (epoch - 1, *estimate)

    def estimateLoads(self, model):
        loads = self.sampleLoads(model)
        if not loads.isfinite().all():
            return None
        mean = loads.mean(dim=1)
        magnitude = mean.norm(dim=1, keepdim=True)
        values = torch.cat((mean[:, (0, 2)], magnitude), dim=1)
        centered = loads - mean[:, None]
        direction = mean / torch.where(magnitude > 0, magnitude, 1)
        magnitude_effect = (centered * direction[:, None]).sum(dim=2, keepdim=True)
        undefined = (magnitude[:, 0] == 0) & (centered != 0).any(dim=(1, 2))
        magnitude_effect[undefined] = float("nan")
        return values, torch.cat((centered[:, :, (0, 2)], magnitude_effect), dim=2)

    def halfWidth(self, effects):
        return 1.96 * effects.std(dim=1, unbiased=True) / math.sqrt(self.samples_per_case)

    def stateDict(self):
        return {
            "signature": self.signature,
            "epochs": self.epochs[:self.count].clone(),
            "history": self.history[:self.count].clone(),
            "previous": self.previous,
        }

    def loadStateDict(self, state, epoch):
        self.count = 0
        self.previous = None
        if state is None or self.signature is None or state.get("signature") != self.signature:
            return
        rows = state["epochs"].cpu() <= epoch
        epochs = state["epochs"].cpu()[rows]
        history = state["history"].cpu()[rows]
        self.count = min(len(epochs), len(self.history))
        self.epochs[:self.count] = epochs[:self.count]
        self.history[:self.count] = history[:self.count]
        previous = state["previous"]
        if previous and self.count and previous[0] == int(self.epochs[self.count - 1]):
            self.previous = previous[0], previous[1].cpu(), previous[2].cpu()
