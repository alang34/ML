import torch
import torch.nn.functional as F
from config import params


def streamwiseVorticity(model, inputs, *, create_graph):
    """Return omega_x * L / Uref from the model's scaled curl velocity."""
    with torch.enable_grad():
        spatial_inputs = inputs.detach().requires_grad_(True)
        prediction = model(spatial_inputs)
        grad_v = torch.autograd.grad(
            prediction[:, 1].sum(), spatial_inputs, create_graph=create_graph, retain_graph=True,
        )[0]
        grad_w = torch.autograd.grad(
            prediction[:, 2].sum(), spatial_inputs, create_graph=create_graph,
        )[0]
    return model.crossflow_ratio * (grad_w[:, 1] - grad_v[:, 2])


def velocityGradient(velocity, inputs, model, *, create_graph):
    gradients = torch.stack([
        torch.autograd.grad(component.sum(), inputs, create_graph=create_graph,
                            retain_graph=create_graph or i < 2)[0][:, :3]
        for i, component in enumerate(velocity.unbind(dim=1))
    ], dim=1)
    l_ref, cross_ref = model.coordinate_lengths
    lengths = inputs.new_tensor((l_ref, cross_ref, cross_ref))
    return gradients / lengths


def deviatoricStrain(gradient, identity):
    divergence = gradient.diagonal(dim1=1, dim2=2).sum(dim=1)
    return gradient + gradient.transpose(1, 2) - (2 / 3) * divergence[:, None, None] * identity


def navierStokesResidual(model, batch):
    """Steady mean momentum balance with the case's frozen SST eddy viscosity."""
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        inputs = batch.inputs.detach().requires_grad_(True)
        prediction = model(inputs)
        velocity = prediction[:, :3]
        gradient = velocityGradient(velocity, inputs, model, create_graph=create_graph)

    l_ref, cross_ref = model.coordinate_lengths
    lengths = inputs.new_tensor((l_ref, cross_ref, cross_ref))
    identity = torch.eye(3, dtype=inputs.dtype, device=inputs.device)
    strain = deviatoricStrain(gradient, identity)
    speed = batch.inputs[:, 3] * max(case["u_ref"] for case in params.CASE_FILES)
    pressure = (prediction[:, 3] - prediction[0, 3]) / batch.density
    stress = (batch.viscosity / speed)[:, None, None] * strain
    flux = velocity[:, :, None] * velocity[:, None, :] + pressure[:, None, None] * identity - stress
    freestream = inputs.new_tensor([1.0, 0.0, 0.0])
    flux = flux - freestream[:, None] * freestream[None, :]
    momentum = (flux[batch.faces] @ batch.area_over_volume[:, :, None]).squeeze(-1)
    continuity = ((velocity[batch.faces] - freestream) * batch.area_over_volume).sum(dim=1)
    contributions = torch.cat((momentum, continuity[:, None]), dim=1)
    residual = contributions.new_zeros((batch.count, 4)).index_add(0, batch.cells, contributions)
    return residual * torch.cat((lengths, lengths[:1]))


def pdeComponentRms(residual):
    rx_rms = torch.sqrt(torch.mean(residual[:, 0] ** 2))
    ry_rms = torch.sqrt(torch.mean(residual[:, 1] ** 2))
    rz_rms = torch.sqrt(torch.mean(residual[:, 2] ** 2))
    rc_rms = torch.sqrt(torch.mean(residual[:, 3] ** 2))

    return rx_rms, ry_rms, rz_rms, rc_rms

def pdeLoss(residual):
    momentum = residual[:, :3]
    return F.smooth_l1_loss(momentum,torch.zeros_like(momentum),beta=5.0)

class LossController:
    def __init__(self, u_loss_fn, v_loss_fn, w_loss_fn, p_loss_fn, pde_loss_fn):
        self.lambda_u = 1.0
        self.lambda_v = 1.0
        self.lambda_w = 1.0
        self.lambda_p = 1.0
        self.lambda_pde = 0.0
        self.lambda_pde_target = 0.0
        self.loss_history = []
        self.u_loss_fn = u_loss_fn
        self.v_loss_fn = v_loss_fn
        self.w_loss_fn = w_loss_fn
        self.p_loss_fn = p_loss_fn
        self.pde_loss_fn = pde_loss_fn
        self.target_scales = None
        self.window = 200
        self.status = -1
        self.pde_grad_ratio = 0.0
        self.gradient_cosine = 0.0
        self.data_grad_norm = 0.0
        self.pde_grad_norm = 0.0
        self.pde_ratio_cap = self.pde_cosine_gate = self.pde_desired_ratio = 0.0
        self.latest_data_loss = self.latest_pde_loss = self.latest_weighted_pde_loss = self.latest_total_loss = 0.0
        self.latest_boundary_loss = self.latest_weighted_boundary_loss = 0.0
        self.latest_vorticity_loss = self.latest_weighted_vorticity_loss = 0.0
        self.latest_objective_gradients = None
    def setTargetScales(self, target_scales):
        if target_scales.shape != (4,):
            raise ValueError("Expected target scales in [u, v, w, p] order")
        self.target_scales = target_scales.detach()

    def recordLosses(self, pred, target, pde_residual):
        if self.target_scales is None:
            raise RuntimeError("Supervised target scales have not been configured")

        scaled_error = (pred - target) / self.target_scales
        zero_error = torch.zeros_like(scaled_error)
        u_loss = self.u_loss_fn(scaled_error[:, 0], zero_error[:, 0])
        v_loss = self.v_loss_fn(scaled_error[:, 1], zero_error[:, 1])
        w_loss = self.w_loss_fn(scaled_error[:, 2], zero_error[:, 2])
        p_loss = self.p_loss_fn(scaled_error[:, 3], zero_error[:, 3])
        pde_loss = self.pde_loss_fn(pde_residual)

        diagnostic_u_loss = self.u_loss_fn(pred[:, 0], target[:, 0])
        diagnostic_v_loss = self.v_loss_fn(pred[:, 1], target[:, 1])
        diagnostic_w_loss = self.w_loss_fn(pred[:, 2], target[:, 2])
        diagnostic_p_loss = self.p_loss_fn(pred[:, 3], target[:, 3])

        self.loss_history.append((
            diagnostic_u_loss.detach().item(), diagnostic_v_loss.detach().item(),
            diagnostic_w_loss.detach().item(), diagnostic_p_loss.detach().item(),
            pde_loss.detach().item(),
            self.lambda_u, self.lambda_v, self.lambda_w, self.lambda_p, self.lambda_pde,
            (
                u_loss + v_loss + w_loss + p_loss + self.lambda_pde*pde_loss
            ).detach().item(),
        ))
        self.loss_history = self.loss_history[-self.window:]
        
        return u_loss, v_loss, w_loss, p_loss, pde_loss
    def update(self, pred, target, pde_residual, epoch, model, boundary_loss=None, boundary_weight=0.0,
               vorticity_loss=None, vorticity_weight=0.0, measure_gradients=False):
        u_loss, v_loss, w_loss, p_loss, pde_loss = self.recordLosses(pred, target, pde_residual)
        data_loss = u_loss + v_loss + w_loss + p_loss
        self.status = 1
        self.lambda_u = self.lambda_v = self.lambda_w = self.lambda_p = 1.0
        if epoch % params.PDE_GRADIENT_EVERY == 0 or self.pde_grad_norm <= 1e-12:
            self.updatePdeLambda(data_loss, pde_loss, model)
        self.smoothPdeWeight()
        terms = {"data": data_loss, "momentum": self.lambda_pde * pde_loss}
        self.latest_boundary_loss = boundary_loss.detach().item() if boundary_loss is not None else 0.0
        self.latest_weighted_boundary_loss = boundary_weight * self.latest_boundary_loss
        if boundary_loss is not None and boundary_weight:
            terms["boundary"] = boundary_weight * boundary_loss
        self.latest_vorticity_loss = vorticity_loss.detach().item() if vorticity_loss is not None else 0.0
        self.latest_weighted_vorticity_loss = vorticity_weight * self.latest_vorticity_loss
        if vorticity_loss is not None and vorticity_weight:
            terms["vorticity"] = vorticity_weight * vorticity_loss
        total_loss = sum(terms.values())
        if measure_gradients:
            self.measureObjectiveGradients(terms, model, epoch)
        
        self.latest_data_loss, self.latest_pde_loss = data_loss.detach().item(), pde_loss.detach().item()
        
        self.latest_weighted_pde_loss = self.lambda_pde*self.latest_pde_loss
        
        self.latest_total_loss = total_loss.detach().item()
        self.loss_history[-1] = self.loss_history[-1][:5] + (
            self.lambda_u, self.lambda_v, self.lambda_w, self.lambda_p,
            self.lambda_pde, self.latest_total_loss,
        )
        
        return total_loss

    def measureObjectiveGradients(self, terms, model, epoch):
        parameters = [p for p in model.parameters() if p.requires_grad]
        norms = {}
        for name, term in terms.items():
            gradients = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
            squared_norm = sum((g.detach().square().sum() for g in gradients if g is not None),
                               term.new_zeros(()))
            norms[name] = squared_norm.sqrt()
        values = dict(zip(norms, torch.stack(list(norms.values())).cpu().tolist()))
        self.latest_objective_gradients = {"epoch": epoch, "norms": values}

    def updatePdeLambda(self, data_loss, pde_loss, model):
        parameters = [p for p in model.parameters() if p.requires_grad]
        data_grads = torch.autograd.grad(data_loss, parameters, retain_graph=True, allow_unused=True)
        pde_grads = torch.autograd.grad(pde_loss, parameters, retain_graph=True, allow_unused=True)
        pairs = [(gd, gp) for gd, gp in zip(data_grads, pde_grads) if gd is not None and gp is not None]
        if not pairs:
            return
        data_norm = torch.sqrt(sum(gd.square().sum() for gd, _ in pairs))
        pde_norm = torch.sqrt(sum(gp.square().sum() for _, gp in pairs))
        cosine = sum((gd*gp).sum() for gd, gp in pairs)/(data_norm*pde_norm).clamp_min(1e-12)
        self.gradient_cosine = 0.95*self.gradient_cosine + 0.05*cosine.detach().item()
        self.data_grad_norm, self.pde_grad_norm = data_norm.detach().item(), pde_norm.detach().item()

        self.pde_ratio_cap = params.PDE_MAX_GRAD_RATIO
        self.pde_cosine_gate = max(0.0, min(1.0, (self.gradient_cosine+0.05)/0.15))
        self.pde_desired_ratio = self.pde_ratio_cap*self.pde_cosine_gate
        self.pde_grad_ratio = 0.95*self.pde_grad_ratio + 0.05*self.pde_desired_ratio
        self.lambda_pde_target = (
            self.pde_grad_ratio * self.data_grad_norm / self.pde_grad_norm
            if self.pde_grad_norm > 1e-12 else 0.0
        )

    def smoothPdeWeight(self):
        interval = params.PDE_GRADIENT_EVERY
        fraction = 1.0 - 0.5 ** (1.0 / params.PDE_WEIGHT_HALF_LIFE)
        smoothed = self.lambda_pde + fraction * (self.lambda_pde_target - self.lambda_pde)
        if self.lambda_pde > 0:
            growth = params.PDE_LAMBDA_MAX_GROWTH_FACTOR ** (1.0 / interval)
            smoothed = min(smoothed, growth * self.lambda_pde)
        self.lambda_pde = smoothed
    
    def pdeStability(self, loss_history, window):
        recent = torch.tensor([l[4] for l in loss_history[-window:]])
        mean = recent.mean()
        if len(recent) < 2:
            return 0.0, mean.item(), 0.0
        std = recent.std()
        cov = std / (mean + 1e-8)
        return cov.item(), mean.item(), std.item()
    def pdeTrend(self, loss_history, window):
        recent = torch.tensor([l[4] for l in loss_history[-window:]])
        if len(recent) < 2:
            return 0.0
        steps = torch.arange(len(recent), dtype=torch.float32)
        steps_centered = steps - steps.mean()
        slope = (steps_centered * (recent - recent.mean())).sum() / (steps_centered**2).sum()
        normalized_slope = slope / (recent.mean() + 1e-8)
        return normalized_slope.item()
    def reportLosses(self):
        return self.loss_history[-1]
