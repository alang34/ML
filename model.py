import math
import torch
from torch import nn
from torch.nn import functional as F

class PINN(nn.Module):
    velocity_representation = "scaled_vector_potential_v1"

    def __init__(self,input_dim, output_dim, width, depth, input_min, input_max, spatial_frequencies=(),
                 l_ref=1.0, cross_ref=1.0, *, streamwise_frequencies=()):
        super().__init__()
        if input_dim != 4 or output_dim != 4:
            raise ValueError("Expected [X, Y, Z, s] inputs and four raw [ax, ay, az, p] outputs")
        self.coordinate_lengths = (float(l_ref), float(cross_ref))
        if not all(math.isfinite(length) and length > 0 for length in self.coordinate_lengths):
            raise ValueError("Reference lengths must be finite and positive")
        self.crossflow_ratio = self.coordinate_lengths[0] / self.coordinate_lengths[1]
        self.register_buffer("input_min", input_min, persistent=False)
        self.register_buffer("input_range", (input_max-input_min).clamp_min(1e-6), persistent=False)
        self.spatial_frequencies = tuple(float(f) for f in spatial_frequencies)
        self.streamwise_frequencies = tuple(float(f) for f in streamwise_frequencies)
        if (len(set(self.streamwise_frequencies)) != len(self.streamwise_frequencies)
                or any(not math.isfinite(f) or f <= 0 or f in self.spatial_frequencies
                       for f in self.streamwise_frequencies)):
            raise ValueError("Streamwise frequencies must be finite, positive, and distinct from existing bands")
        self.register_buffer("fourier_frequencies", input_min.new_tensor(self.spatial_frequencies), persistent=False)
        self.register_buffer("streamwise_angular_frequencies",
                             torch.pi * input_min.new_tensor(self.streamwise_frequencies), persistent=False)
        self.base_feature_count = input_dim + 6*len(self.spatial_frequencies)
        self.input_layer = nn.Linear(self.base_feature_count + 2*len(self.streamwise_frequencies), width)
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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return normalized [u, v, w, p] using the physically scaled curl."""
        features = 2.0 * (inputs - self.input_min) / self.input_range - 1.0
        if self.streamwise_frequencies:
            streamwise_phase = features[:, :1] * self.streamwise_angular_frequencies
            streamwise_sin, streamwise_cos = streamwise_phase.sin(), streamwise_phase.cos()
        if self.spatial_frequencies:
            frequencies = torch.pi * self.fourier_frequencies
            phase = features[:, :3, None] * frequencies
            sin, cos = phase.sin(), phase.cos()
            features = torch.cat((features, sin.flatten(1), cos.flatten(1)), dim=1)
        if self.streamwise_frequencies:
            streamwise = torch.stack((streamwise_sin, streamwise_cos), dim=-1).flatten(1)
            features = torch.cat((features, streamwise), dim=1)

        layers = (self.input_layer, *self.hidden_layers)
        activations = []
        for layer in layers:
            features = layer(features).tanh()
            activations.append(features)
        pressure = F.linear(features, self.output_layer.weight[3:], self.output_layer.bias[3:])

        jacobian = self.output_layer.weight[None, :3, :]
        for layer, activation in zip(reversed(layers), reversed(activations)):
            slope = 1.0 - activation.square()
            jacobian = (jacobian * slope.unsqueeze(1)) @ layer.weight

        spatial = jacobian[:, :, :3]
        if self.spatial_frequencies:
            feature_start = self.input_min.numel()
            d_sin, d_cos = jacobian[:, :, feature_start:self.base_feature_count].chunk(2, dim=-1)
            shape = (inputs.shape[0], 3, 3, len(self.spatial_frequencies))
            fourier_slopes = d_sin.reshape(shape) * cos[:, None] - d_cos.reshape(shape) * sin[:, None]
            spatial = spatial + (fourier_slopes * frequencies).sum(dim=-1)
        if self.streamwise_frequencies:
            d_sin, d_cos = jacobian[:, :, self.base_feature_count:].unflatten(-1, (-1, 2)).unbind(-1)
            streamwise_slopes = d_sin * streamwise_cos[:, None] - d_cos * streamwise_sin[:, None]
            dx = (streamwise_slopes * self.streamwise_angular_frequencies).sum(dim=-1, keepdim=True)
            spatial = spatial + F.pad(dx, (0, 2))
        ax, ay, az = (spatial * (2.0 / self.input_range[:3])).unbind(dim=1)
        beta = self.crossflow_ratio
        velocity = torch.stack((
            1.0 + beta * (az[:, 1] - ay[:, 2]),
            beta * ax[:, 2] - az[:, 0],
            ay[:, 0] - beta * ax[:, 1],
        ), dim=1)
        return torch.cat((velocity, pressure), dim=1)
