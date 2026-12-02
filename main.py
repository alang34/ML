import os

import torch
import torch.nn as nn
from pathlib import Path
from config import params
from model import PINN
from data import OpenFOAMDataSet
from losses import LossController, navierStokesResidual, pdeLoss
from training import Trainer
from diagnostics import Diagnoser
from forces import ForceDiagnostics
from colloc import Collocator
from checkpoint import CheckpointManager
from boundaries import VelocityBoundaries, WallPressureSupervision
from dashboard.monitor import Monitor
from wallGeometry import WallGeometry

def main():
    config = params()

    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    torch.set_num_threads(cpu_count)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    print(f"Training device: {device} | PyTorch CPU threads: {torch.get_num_threads()}")
    csv_files = [case["path"] for case in config.CASE_FILES]
    force_samples = config.FORCE_SAMPLES_PER_CASE
    training_cylinder = config.TRAINING_CYLINDER
    data = OpenFOAMDataSet(
        csv_files, ["x", "y", "z", "u_ref"], ["u", "v", "w", "p"], config.N_TRAIN_POINTS, config.N_VAL_POINTS,
        seed=config.SEED, persistent_wake_fraction=config.SUPERVISED_PERSISTENT_WAKE_FRACTION,
        near_wall_count=config.N_NEAR_WALL_TRAIN_POINTS,
        near_body_distance=config.SUPERVISED_NEAR_BODY_DISTANCE, wake_deficit=config.SUPERVISED_WAKE_DEFICIT,
        supervise_vorticity=config.VORTICITY_LOSS_WEIGHT > 0,
        load_eddy_viscosity=True,
        load_wall_viscosity=force_samples > 0,
        training_cylinder=training_cylinder,
        wall_momentum_sampling=config.CFD_STENCIL_DIR is not None,
        validation_batches=config.VALIDATION_BATCHES,
    )
    lower, upper = data.training_bounds
    l_ref, cross_ref = config.CASE_FILES[0]["l_ref"], config.CASE_FILES[0]["cross_ref"]
    if any((case["l_ref"], case["cross_ref"]) != (l_ref, cross_ref) for case in config.CASE_FILES):
        raise ValueError("CFD cases must share reference lengths")
    model = PINN(config.INPUT_VECTOR, config.OUTPUT_VECTOR, config.HIDDEN_WIDTH, config.HIDDEN_LAYERS, lower, upper,
                 spatial_frequencies=config.SPATIAL_FOURIER_FREQUENCIES, l_ref=l_ref, cross_ref=cross_ref,
                 streamwise_frequencies=config.STREAMWISE_FOURIER_FREQUENCIES,
                 wall_geometry=WallGeometry.fromCase(config.CASE_FILES[0], cache_dir=".cache/wall_geometry")).to(device)
    with torch.no_grad():
        model.output_layer.bias[:3].zero_()
        model.output_layer.bias[3].copy_(data.target_mean[3].to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR, foreach=device.type == "mps")

    scheduler = None
    data_loss = nn.MSELoss()
    loss_controller = LossController(
        u_loss_fn=data_loss, v_loss_fn=data_loss, w_loss_fn=data_loss, p_loss_fn=data_loss, pde_loss_fn=pdeLoss,
    )

    momentum_residual = navierStokesResidual
    if config.CFD_STENCIL_DIR is not None:
        from cfdStencil import cfdMomentumResidual

        momentum_residual = cfdMomentumResidual
    def buildPhysics():
        collocator = Collocator(
            config.CASE_FILES, data.eddy_viscosity, model, momentum_residual,
            pool_size=config.COLLOCATION_CELLS_PER_CASE, refresh=config.COLLOCATION_REFRESH_EVERY,
            seed=config.SEED, device=device, region_quotas=config.COLLOCATION_REGION_QUOTAS,
            training_cylinder=training_cylinder, stencil_dir=config.CFD_STENCIL_DIR,
        )
        boundaries = None
        if config.BOUNDARY_LOSS_WEIGHT > 0 or force_samples > 0:
            boundaries = VelocityBoundaries(
                config.CASE_FILES, config.BOUNDARY_POINTS_PER_GROUP, config.SEED, device,
                wall_viscosity=data.wall_eddy_viscosity if force_samples > 0 else None,
                wall_only=True, training_cylinder=training_cylinder,
            )
        wall_pressure = None
        if config.WALL_PRESSURE_WEIGHT > 0:
            wall_pressure = WallPressureSupervision(
                config.CASE_FILES, config.WALL_PRESSURE_SAMPLES_PER_CASE,
                config.SEED, device, training_cylinder=training_cylinder,
            )
        forces = None
        if force_samples > 0 and boundaries.force_surfaces:
            forces = ForceDiagnostics(
                boundaries.force_surfaces, force_samples, config.EPOCHS, config.SEED, device,
            )
        return collocator, boundaries, wall_pressure, forces

    diagnostics = Diagnoser(
        loss_controller=loss_controller, u_ref=max(case["u_ref"] for case in config.CASE_FILES),
        config=config, model=model, data=data, save_dir="diagnostics",
    )
    monitor = Monitor("dashboard")

    checkpoint_manager = CheckpointManager(config.CHECKPOINT_DIR)
    trainer = Trainer(
        model, dashboard_monitor=monitor, optimizer=optimizer, data=data, pde_residual=momentum_residual,
        loss_controller=loss_controller, config=config, diagnostics=diagnostics, build_physics=buildPhysics,
        checkpoint_manager=checkpoint_manager, scheduler=scheduler, device=device,
    )

    if (config.AUTO_RESUME and checkpoint_manager.hasCheckpoint()):
        checkpoint_manager.load(trainer, which="latest")
    if config.N_NEAR_WALL_TRAIN_POINTS:
        data.weightWallSampling(model, None, config.SEED, draw_seed=config.SEED)
    data.startTrainingRotation(config.SUPERVISED_BATCHES, config.SEED,
                               state=getattr(trainer, "saved_training_rotation", None))
    trainer.train()

if __name__ == "__main__":
    main()
