import torch

from losses import velocityGradient


@torch.no_grad()
def captureWallSurfaces(trainer):
    model = trainer.model
    surfaces = []
    for group, faces, _ in getattr(trainer.boundaries, "groups", ()):
        if group != "wall":
            continue
        sample = faces[torch.linspace(0, len(faces) - 1, min(len(faces), 2048)).long()]
        with torch.enable_grad():
            points = sample[:, :4].to(trainer.device).detach().requires_grad_(True)
            wall, global_only, _ = model(points, return_wall=True)
            global_gradient = velocityGradient(global_only, points, model, create_graph=False, retain_graph=True)
            gradient = velocityGradient(wall[:, :3], points, model, create_graph=False)
        surfaces.append((sample.cpu(), *(value.detach().cpu()
                                         for value in (wall, global_only, gradient, global_gradient))))
    return surfaces
