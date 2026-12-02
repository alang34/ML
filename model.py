import math
import torch
from torch import nn
from torch.nn import functional as F

class PINN(nn.Module):
    velocity_representation = "scaled_vector_potential_v1"

    def __init__(self, input_dim, output_dim, width, depth, input_min, input_max, spatial_frequencies=(),
                 l_ref=1.0, cross_ref=1.0, *, streamwise_frequencies=(), wall_geometry=None):
        super().__init__()
        if input_dim != 4 or output_dim != 4:
            raise ValueError("Expected [X, Y, Z, s] inputs and four raw [ax, ay, az, p] outputs")
        self.coordinate_lengths = (float(l_ref), float(cross_ref))
        if not all(math.isfinite(length) and length > 0 for length in self.coordinate_lengths):
            raise ValueError("Reference lengths must be finite and positive")
        self.crossflow_ratio = self.coordinate_lengths[0] / self.coordinate_lengths[1]
        self.register_buffer("input_min", input_min, persistent=False)
        self.register_buffer("input_range", (input_max - input_min).clamp_min(1e-6), persistent=False)
        self.spatial_frequencies = tuple(float(f) for f in spatial_frequencies)
        self.streamwise_frequencies = tuple(float(f) for f in streamwise_frequencies)
        if (len(set(self.streamwise_frequencies)) != len(self.streamwise_frequencies)
                or any(not math.isfinite(f) or f <= 0 or f in self.spatial_frequencies
                       for f in self.streamwise_frequencies)):
            raise ValueError("Streamwise frequencies must be finite, positive, and distinct from existing bands")
        self.register_buffer("fourier_frequencies", input_min.new_tensor(self.spatial_frequencies), persistent=False)
        self.register_buffer("streamwise_angular_frequencies",
                             torch.pi * input_min.new_tensor(self.streamwise_frequencies), persistent=False)
        self.base_feature_count = input_dim + 6 * len(self.spatial_frequencies)
        self.input_layer = nn.Linear(self.base_feature_count + 2 * len(self.streamwise_frequencies), width)
        self.hidden_layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
        self.output_layer = nn.Linear(width, output_dim)
        if self.spatial_frequencies:
            nn.init.xavier_uniform_(self.input_layer.weight[:, :self.base_feature_count],
                                    gain=nn.init.calculate_gain("tanh"))
            nn.init.zeros_(self.input_layer.bias)
            for layer in self.hidden_layers:
                nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(layer.bias)
            with torch.no_grad():
                self.input_layer.weight[:, input_dim:self.base_feature_count].div_(
                    self.fourier_frequencies.abs().clamp_min(1.0).repeat(6)
                )
        if self.streamwise_frequencies:
            with torch.no_grad():
                self.input_layer.weight[:, self.base_feature_count:].zero_()
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.wall_geometry = wall_geometry
        if wall_geometry is not None:
            self.velocity_representation = "scaled_vector_potential_wall_correction_v1"
            self.wall_layers = nn.ModuleList((nn.Linear(16, 32), nn.Linear(32, 32), nn.Linear(32, 3)))
            nn.init.zeros_(self.wall_layers[-1].weight)
            nn.init.zeros_(self.wall_layers[-1].bias)

    def encodeInputs(self, inputs, *, derivatives=True):
        normalized = features = 2.0 * (inputs - self.input_min) / self.input_range - 1.0
        if derivatives:
            coordinate_jacobian = F.pad(torch.diag(2.0 / self.input_range[:3]), (0, 1))
            spatial = [coordinate_jacobian.expand(len(inputs), -1, -1)]
        if self.spatial_frequencies:
            frequencies = torch.pi * self.fourier_frequencies
            phase = normalized[:, :3, None] * frequencies
            sin, cos = phase.sin(), phase.cos()
            features = torch.cat((features, sin.flatten(1), cos.flatten(1)), dim=1)
            if derivatives:
                axis = coordinate_jacobian[:, :3, None]
                spatial.extend(((axis * (cos * frequencies)[:, None]).flatten(2),
                                (-axis * (sin * frequencies)[:, None]).flatten(2)))
        if self.streamwise_frequencies:
            phase = normalized[:, :1] * self.streamwise_angular_frequencies
            sin, cos = phase.sin(), phase.cos()
            streamwise = torch.stack((sin, cos), dim=-1).flatten(1)
            features = torch.cat((features, streamwise), dim=1)
            if derivatives:
                slopes = torch.stack((cos, -sin), dim=-1)
                slopes = (slopes * self.streamwise_angular_frequencies[:, None]).flatten(1)
                spatial.append(coordinate_jacobian[:, :1] * slopes[:, None])
        return normalized, features, torch.cat(spatial, dim=2) if derivatives else None

    @torch.no_grad()
    def prepareInputs(self, inputs):
        """Cache features and geometry for fixed points without spatial autograd."""
        geometry = self.wall_geometry(inputs) if self.wall_geometry is not None else None
        if geometry is not None:
            geometry = (*geometry, torch.where(geometry[3] > 0)[0])
        return (*self.encodeInputs(inputs), geometry)

    def forward(self, inputs: torch.Tensor, *, return_wall=False, pressure_only=False, prepared=None,
                wall_lookup=None, global_only=False, return_correction=False):
        """Return normalized [u, v, w, p] using the physically scaled curl."""
        if prepared is not None and not inputs.requires_grad and not pressure_only:
            normalized, features, jacobian, geometry = prepared
        else:
            normalized, features, jacobian = self.encodeInputs(inputs, derivatives=not pressure_only)
            geometry = None

        for layer in (self.input_layer, *self.hidden_layers):
            features = layer(features).tanh()
            if not pressure_only:
                jacobian = F.linear(jacobian, layer.weight) * (1.0 - features.square())[:, None]
        if pressure_only:
            return F.linear(features, self.output_layer.weight[3:], self.output_layer.bias[3:])
        raw = self.output_layer(features)
        spatial = F.linear(jacobian, self.output_layer.weight[:3]).transpose(1, 2)
        global_velocity = self.curlVelocity(spatial)
        velocity = global_velocity
        gate_values = None
        if self.wall_geometry is not None and not global_only:
            if geometry is None:
                if wall_lookup is None:
                    geometry = self.wall_geometry(inputs)
                    active = torch.where(geometry[3] > 0)[0]
                else:
                    lookup, active = wall_lookup
                    geometry = self.wall_geometry(inputs, lookup=lookup)
                geometry = (*geometry, active)
            rows, distance, distance_gradient, gate, gate_gradient, normal, normal_jacobian, active = geometry
            selected = rows[active]
            pressure_jacobian = F.linear(jacobian[selected], self.output_layer.weight[3:]).transpose(1, 2)
            raw_jacobian = torch.cat((spatial[selected], pressure_jacobian), dim=1)
            correction = self.wallJacobian(normalized[selected], raw[selected], raw_jacobian,
                                           distance[active], distance_gradient[active],
                                           gate[active], gate_gradient[active],
                                           normal[active], normal_jacobian[active], inputs[selected, :3])
            correction = self.curlVelocity(correction, background=0.0)
            if return_correction:
                correction = torch.zeros_like(global_velocity).index_add(0, selected, correction)
                active_rows = torch.zeros(len(inputs), dtype=torch.bool, device=inputs.device)
                active_rows[selected] = True
                return torch.cat((global_velocity, raw[:, 3:4]), dim=1), correction, active_rows
            velocity = velocity.index_add(0, selected, correction)
            if return_wall:
                gate_values = gate.new_zeros(len(inputs)).index_copy(0, rows, gate)
        prediction = torch.cat((velocity, raw[:, 3:4]), dim=1)
        if return_wall:
            return prediction, global_velocity, gate_values
        return prediction
    def wallJacobian(self, position, raw, raw_jacobian, distance, distance_gradient, gate, gate_gradient,
                     normal, normal_jacobian, xyz):
        coordinate = distance / 0.005
        crossflow = xyz[:, 1:]
        radius = torch.linalg.vector_norm(crossflow, dim=1, keepdim=True)
        axial_offsets = self.wall_geometry.axial_ends - xyz[:, :1]
        edge_intercept, edge_slope = self.wall_geometry.fin_edge.unbind()
        edge_offset = edge_intercept + edge_slope * radius - xyz[:, :1]
        features = torch.cat((position, coordinate.asinh()[:, None], raw, normal, radius, axial_offsets,
                              edge_offset), dim=1)
        first, second, output = self.wall_layers
        a = first(features).tanh()
        b = second(a).tanh()
        correction = output(b)
        distance_slope = distance_gradient / (0.005 * (1 + coordinate.square()).sqrt())[:, None]
        radius_gradient = F.pad(crossflow / torch.where(radius > 0, radius, 1.0), (1, 0))
        position_gradient = F.pad(torch.diag(2.0 / self.input_range[:3]), (0, 0, 0, 1))
        axial_gradient = xyz.new_tensor((-1.0, 0.0, 0.0)).expand(len(xyz), 1, 3)
        feature_gradient = torch.cat((
            position_gradient.expand(len(xyz), -1, -1), distance_slope[:, None],
            raw_jacobian, normal_jacobian, radius_gradient[:, None],
            axial_gradient.expand(-1, 2, -1),
            axial_gradient + edge_slope * radius_gradient[:, None],
        ), dim=1)
        derivative = (first.weight @ feature_gradient) * (1 - a.square())[:, :, None]
        derivative = (second.weight @ derivative) * (1 - b.square())[:, :, None]
        derivative = output.weight @ derivative
        return gate[:, None, None] * derivative + correction[:, :, None] * gate_gradient[:, None, :]

    def curlVelocity(self, spatial, background=1.0):
        ax, ay, az = spatial.unbind(dim=1)
        beta = self.crossflow_ratio
        return torch.stack((
            background + beta * (az[:, 1] - ay[:, 2]),
            beta * ax[:, 2] - az[:, 0],
            ay[:, 0] - beta * ax[:, 1],
        ), dim=1)
