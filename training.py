from enum import Enum, auto
from concurrent.futures import ThreadPoolExecutor
import math
from time import perf_counter, time
import torch
from torch.nn.functional import smooth_l1_loss
from losses import streamwiseVorticity
from validation import validation
from dashboard.livePlots import (
    applyLowerBounds, diagnosticCharts, historyCharts, lowerBounds, recordMomentumSnapshot, wallCharts,
)
from dashboard.renderWorker import captureWallSurfaces
from dashboard.hardware import sampleHardware
from dashboard.server import startDashboardServer
import webbrowser

class TrainingPhase(Enum):
    SUPERVISED = auto()
    PDE_AUTO = auto()

class Trainer:
    def __init__(self, model, dashboard_monitor, optimizer, data, pde_residual, loss_controller,
                 config, diagnostics, build_physics, checkpoint_manager, scheduler, device):
        self.model = model
        self.dashboard_monitor = dashboard_monitor
        self.optimizer = optimizer
        self.data = data
        self.pde_residual = pde_residual
        self.loss_controller = loss_controller
        self.boundaries = self.forces = self.wall_pressure = None
        self.build_physics = build_physics
        self.config = config
        self.diagnostics = diagnostics
        self.latest_stats = None
        self.latest_fields = None
        self.latest_pde_components = None
        self.latest_vorticity_validation = None
        self.momentum_p99 = []
        self.momentum_tail = None
        self.plot_bounds = {}
        self.history_bounds_ready = False
        self.validation_bound_samples = []
        self.collocator = self._wall_sampling_stencils = None
        self.checkpoint_manager = checkpoint_manager
        self.scheduler = scheduler
        self._sampling_worker = None
        self._momentum_worker = None
        self._next_momentum_batch = None
        self._prefetch = None
        self._prefetch_epoch = None
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        self.initial_lr = float(config.LR)
        if getattr(config, "VORTICITY_LOSS_WEIGHT", 0.0) > 0 and config.VORTICITY_POINTS_PER_CASE <= 0:
            raise ValueError("Wake vorticity supervision requires VORTICITY_POINTS_PER_CASE > 0")
        if config.LR_DECAY_HALF_LIFE <= 0 or not 0 < config.LR_MIN <= self.initial_lr:
            raise ValueError("Learning rate decay requires a positive half-life and 0 < LR_MIN <= LR")

        self.model.to(self.device)
        self._train_source = self._val_source = None
        self._train_chunks = self._val_chunks = ()

        target_scales = getattr(self.data, "target_scales", None)
        if target_scales is None:
            target_scales = self.data.train_targets.std(dim=0).clamp_min(1e-6)
        self.target_scales = target_scales.to(self.device)

        if self.target_scales.shape != (4,):
            raise ValueError("Expected four supervised scales in [u, v, w, p] order")
        self.loss_controller.setTargetScales(self.target_scales)
        print("Supervised target scales [u, v, w, p]:", self.target_scales)

        self.epoch = 0
        self.phase = TrainingPhase.SUPERVISED
        self._last_residual = None

    def startPhysics(self):
        if self.collocator is None and self.epoch >= self.config.PHYSICS_START_EPOCH:
            self.collocator, self.boundaries, self.wall_pressure, self.forces = self.build_physics()
            if getattr(self.model, "wall_geometry", None) is not None:
                self._wall_sampling_stencils = self.collocator.stencils
            self.phase = TrainingPhase.PDE_AUTO

    def requireFinite(self, value, name):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite {name} at epoch {self.epoch}")

    def trainingData(self):
        if self._train_source is not self.data.train_indices:
            self._train_source = self.data.train_indices
            self._train_chunks = self.prepareChunks(
                self._train_source, self.data.train_inputs, self.data.train_targets, self._train_chunks,
                chunk_size=8192 if torch.device(self.device).type == "mps" else 4096,
            )
            self._train_batches = tuple((inputs, prepared) for _, inputs, _, prepared in self._train_chunks)
            self._train_targets = torch.cat([targets for _, _, targets, _ in self._train_chunks])
        return self._train_targets

    def prepareChunks(self, indices, inputs, targets, previous, *, chunk_size=4096):
        chunks = []
        # Reuse chunks whose rows did not rotate.
        for slot, rows in enumerate(indices.split(chunk_size)):
            if slot < len(previous) and torch.equal(rows, previous[slot][0]):
                chunks.append(previous[slot])
                continue
            start = slot * chunk_size
            batch = inputs[start:start + len(rows)].to(self.device)
            values = targets[start:start + len(rows)].to(self.device)
            chunks.append((rows, batch, values, self.prepareModelInputs(batch)))
        return tuple(chunks)

    def prepareModelInputs(self, inputs):
        prepare = getattr(self.model, "prepareInputs", None)
        return prepare(inputs) if prepare is not None else None

    def train(self):
        runtime = self.diagnostics.runtime
        runtime.startSession(self.epoch)
        self.dashboard_server = startDashboardServer(self.dashboard_monitor.dashboard_dir, port=8000)
        webbrowser.open("http://localhost:8000/index.html")
        hardware = []
        hardware_job = None
        last_live_update = -math.inf
        try:
            with ThreadPoolExecutor(max_workers=1) as sampler, ThreadPoolExecutor(max_workers=1) as momentum, ThreadPoolExecutor(max_workers=1) as hardware_worker:
                self._sampling_worker = sampler
                self._momentum_worker = momentum if torch.device(self.device).type == "mps" else None
                self.prefetchTraining()
                while self.epoch < self.config.EPOCHS:
                    started = perf_counter()
                    event = self.checkpoint_manager.collectSave()
                    if event is not None:
                        runtime.logEvent(event)
                    phase = perf_counter()
                    toLog = self.trainStep()
                    self.diagnostics.log(self.epoch, toLog, self.latest_pde_components)
                    train_seconds = perf_counter() - phase

                    supervised = self.phase is TrainingPhase.SUPERVISED
                    plot_every = self.config.SUPERVISED_PLOT_EVERY if supervised else self.config.PLOT_EVERY
                    plot_due = self.epoch % plot_every == 0
                    validation_due = plot_due or self.epoch % self.config.VALIDATION_EVERY == 0
                    phase = perf_counter()
                    if validation_due:
                        _, _, wall_validation = self.validate(capture_wall=plot_due and self.collocator is not None)
                    validation_seconds = perf_counter() - phase if validation_due else 0.0
                    phase = perf_counter()
                    if plot_due:
                        if hardware_job is None or hardware_job.done():
                            if hardware_job is not None:
                                hardware_job.result()
                            hardware[:] = [row for row in hardware if row["epoch"] > self.epoch - 20000]
                            hardware_job = hardware_worker.submit(sampleHardware, self.epoch, hardware)
                        residuals = None
                        if self.collocator is not None:
                            residuals = self.collocator.residualSnapshot()
                            recordMomentumSnapshot(self, residuals[1])
                        diagnostic = diagnosticCharts(self, residuals)
                        diagnostic["updated_at"] = time()
                        self.dashboard_monitor.writeJson(self.dashboard_monitor.dashboard_dir / "diagnostic_charts.json", diagnostic)
                        if wall_validation is not None:
                            wall = wallCharts(self, wall_validation, captureWallSurfaces(self))
                            for key, value in lowerBounds(wall["groups"]).items():
                                self.plot_bounds.setdefault(key, value)
                            applyLowerBounds(wall["groups"], self.plot_bounds)
                            wall["updated_at"] = time()
                            self.dashboard_monitor.writeJson(self.dashboard_monitor.dashboard_dir / "wall_charts.json", wall)
                    capture_seconds = perf_counter() - phase if plot_due else 0.0
                    status_every = self.config.SUPERVISED_PRINT_EVERY if supervised else self.config.PRINT_EVERY
                    status_due = self.epoch % status_every == 0
                    phase = perf_counter()
                    if status_due:
                        self.dashboard_monitor.update(self)
                    status_seconds = perf_counter() - phase if status_due else 0.0
                    checkpoint_due = (self.epoch % self.config.CHECKPOINT_SAVE_EVERY == 0
                                      or self.epoch == self.config.PHYSICS_START_EPOCH)
                    phase = perf_counter()
                    if checkpoint_due:
                        event = self.checkpoint_manager.collectSave(wait=True)
                        if event is not None:
                            runtime.logEvent(event)
                        checkpoint = self.checkpoint_manager.buildState(self, self.epoch, include_runtime=False)
                    checkpoint_seconds = perf_counter() - phase if checkpoint_due else 0.0
                    runtime.logEpoch(self.epoch, started,
                                     (train_seconds, validation_seconds, capture_seconds,
                                      status_seconds, checkpoint_seconds), self.step_timing)
                    if checkpoint_due:
                        checkpoint["diagnostics"]["runtime"] = runtime.stateDict()
                        self.checkpoint_manager.queueState(checkpoint)
                    now = perf_counter()
                    if now - last_live_update >= 1 or self.epoch + 1 == self.config.EPOCHS:
                        history = historyCharts(self, hardware)
                        if not self.history_bounds_ready:
                            early = historyCharts(self, hardware, early=True)
                            self.plot_bounds.update(lowerBounds(early["groups"]))
                            self.history_bounds_ready = self.epoch >= early["epoch"]
                        for key, value in lowerBounds(history["groups"]).items():
                            self.plot_bounds.setdefault(key, value)
                        applyLowerBounds(history["groups"], self.plot_bounds)
                        history["updated_at"] = time()
                        self.dashboard_monitor.writeJson(self.dashboard_monitor.dashboard_dir / "live_charts.json", history)
                        last_live_update = now
                    self.epoch += 1
                event = self.checkpoint_manager.collectSave(wait=True)
                if event is not None:
                    runtime.logEvent(event)
                self.dashboard_monitor.update(self)
        finally:
            self.checkpoint_manager.close()

    def prefetchTraining(self, *, after_current=False):
        if self.data.rolling_training or self._wall_sampling_stencils is not None:
            return
        interval = self.config.SUPERVISED_REFRESH_EVERY
        start = self.epoch + int(after_current)
        next_epoch = max(interval, ((start + interval - 1) // interval) * interval)
        self._prefetch_epoch = next_epoch
        self._prefetch = (self._sampling_worker.submit(self.data.drawTraining, self.config.SEED + next_epoch)
                          if next_epoch < self.config.EPOCHS else None)

    def trainStep(self):
        self.startPhysics()
        physics_active = self.collocator is not None
        force_seconds = 0.0
        measure_forces = self.forces is not None and self.epoch % self.config.FORCE_DIAGNOSTICS_EVERY == 0
        if measure_forces:
            phase = perf_counter()
            self.forces.startStep(self.epoch, self.model)
            force_seconds = perf_counter() - phase
        self.updateLearningRate()
        self.optimizer.zero_grad(set_to_none=True)
        if (not self.data.rolling_training and self.epoch > 0
                and self.epoch % self.config.SUPERVISED_REFRESH_EVERY == 0):
            if self._wall_sampling_stencils is not None:
                self.data.weightWallSampling(self.model, self._wall_sampling_stencils, self.config.SEED,
                                             draw_seed=self.config.SEED + self.epoch)
            elif self._prefetch is not None and self._prefetch_epoch == self.epoch:
                self.data.setTraining(self._prefetch.result())
            else:
                self.data.refreshTraining(self.config.SEED + self.epoch)
            if self._sampling_worker is not None:
                self.prefetchTraining(after_current=True)
            print(f"Refreshed supervised training set at epoch {self.epoch}")
        targets = self.trainingData()
        wall_parameters = ()
        correction_loss = near_wall_loss = None
        if getattr(self.model, "wall_geometry", None) is not None:
            predictions, corrections, active_rows = zip(*(
                self.model(batch, prepared=prepared, return_correction=True)
                for batch, prepared in self._train_batches
            ))
            global_prediction = torch.cat(predictions)
            correction = torch.cat(corrections)
            target_velocity = targets[:, :3]
            velocity = global_prediction[:, :3] + correction
            pred = torch.cat((velocity, global_prediction[:, 3:]), dim=1)
            if physics_active:
                active = torch.cat(active_rows)
                correction_target = target_velocity - global_prediction[:, :3]
                count = 3 * active.sum().clamp_min(1)
                correction_loss = ((correction - correction_target.detach()).square().sum(dim=1) * active).sum() / count
                near_wall_loss = ((correction - correction_target).square().sum(dim=1) * active).sum() / count
                wall_parameters = tuple(self.model.wall_layers.parameters())
        else:
            predictions = [self.model(batch, prepared=prepared) if prepared is not None else self.model(batch)
                           for batch, prepared in self._train_batches]
            global_prediction = pred = predictions[0] if len(predictions) == 1 else torch.cat(predictions, dim=0)
        check_finite = self.epoch % self.config.FINITE_CHECK_EVERY == 0
        if check_finite:
            self.requireFinite(pred, "model prediction")

        controller = self.loss_controller
        residual = None
        self._last_residual = self.latest_pde_components = None
        rescore_seconds = momentum_seconds = momentum_prepare_seconds = 0.0
        if physics_active:
            pde_gradients = (controller.pdeGradientCheckDue(self.epoch)
                             or controller.lambda_pde > 0 or controller.lambda_pde_target > 0)
            last_refresh = self.collocator.last_refresh
            phase = perf_counter()
            self.collocator.refreshIfDue(self.epoch)
            rescore_seconds = perf_counter() - phase if self.collocator.last_refresh != last_refresh else 0.0
            phase = perf_counter()
            if (pde_gradients or self.epoch % self.config.INACTIVE_PDE_LOG_EVERY == 0
                    or self.epoch % self.config.PLOT_EVERY == 0):
                cells = self.momentumBatch(pde_gradients)
                momentum_prepare_seconds = perf_counter() - phase
                with torch.set_grad_enabled(pde_gradients):
                    residual = self.pde_residual(self.model, cells)
                if check_finite:
                    self.requireFinite(residual, "PDE residual")
                self._last_residual = residual.detach()
                momentum_seconds = perf_counter() - phase

        boundary_loss = None
        if self.boundaries is not None and self.config.BOUNDARY_LOSS_WEIGHT > 0:
            boundary_batch = self.boundaries.sample()
            if wall_parameters:
                boundary_loss, wall_boundary_loss = self.boundaries.loss(
                    self.model, boundary_batch, correction_target=True)
                if wall_boundary_loss is not None:
                    correction_loss = correction_loss + self.config.BOUNDARY_LOSS_WEIGHT * wall_boundary_loss
            else:
                boundary_loss = self.boundaries.loss(self.model, boundary_batch)
        wall_pressure_weight = getattr(self.config, "WALL_PRESSURE_WEIGHT", 0.0)
        wall_pressure_loss = None
        if self.wall_pressure is not None and wall_pressure_weight > 0:
            wall_pressure_loss = self.wall_pressure.loss(self.model, self.epoch)
        vorticity_weight = getattr(self.config, "VORTICITY_LOSS_WEIGHT", 0.0)
        vorticity_loss = self.wakeVorticityLoss() if physics_active and vorticity_weight > 0 else None
        gradient_interval = getattr(self.config, "LOSS_GRADIENT_DIAGNOSTIC_EVERY", 0)
        loss = self.loss_controller.update(
            pred, targets, residual, epoch=self.epoch, model=self.model,
            boundary_loss=boundary_loss, boundary_weight=getattr(self.config, "BOUNDARY_LOSS_WEIGHT", 0.0),
            near_wall_loss=near_wall_loss,
            wall_pressure_loss=wall_pressure_loss, wall_pressure_weight=wall_pressure_weight,
            vorticity_loss=vorticity_loss, vorticity_weight=vorticity_weight,
            measure_gradients=physics_active and gradient_interval > 0 and (
                self.loss_controller.latest_objective_gradients is None or self.epoch % gradient_interval == 0
            ),
        )
        if not math.isfinite(controller.latest_total_loss):
            raise FloatingPointError(f"Non-finite total loss at epoch {self.epoch}")
        wall_gradients = (torch.autograd.grad(correction_loss, wall_parameters, retain_graph=True)
                          if wall_parameters else ())
        loss.backward()
        for parameter, gradient in zip(wall_parameters, wall_gradients):
            parameter.grad.add_(gradient)
        if check_finite:
            gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
            if gradients and not torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all():
                raise FloatingPointError(f"Non-finite model gradient at epoch {self.epoch}")
        self.optimizer.step()
        if self.data.rolling_training and self.epoch % self.config.SUPERVISED_REFRESH_EVERY == 0:
            with torch.no_grad():
                global_error = (global_prediction - targets).norm(dim=1).cpu()
                wall_error = (pred[:, :3] - targets[:, :3]).norm(dim=1).cpu()
                self.data.advanceTraining(global_error, wall_error)
        if self._last_residual is not None and (
                self.epoch % self.config.PRINT_EVERY == 0 or self.epoch % self.config.PLOT_EVERY == 0):
            self.recordResidual()
        if measure_forces:
            phase = perf_counter()
            self.forces.record(self.epoch, self.model)
            force_seconds += perf_counter() - phase
        self.step_timing = (rescore_seconds, momentum_seconds, force_seconds,
                            controller.pde_gradient_seconds, controller.objective_gradient_seconds,
                            momentum_prepare_seconds)
        return self.loss_controller.reportLosses()

    def momentumBatch(self, pde_gradients):
        if self._momentum_worker is None or self.collocator.stencils is None:
            return self.collocator.getRefresh(self.config.N_COLLOCATION, epoch=self.epoch)

        queued = self._next_momentum_batch
        if queued is not None and queued[0] == self.epoch:
            cells = queued[1].result().to(self.device)
            self._next_momentum_batch = None
        else:
            generator = torch.Generator().manual_seed(self.config.SEED + self.epoch)
            cells = self.collocator.batch(self.collocator.sampleCells(self.config.N_COLLOCATION, generator=generator))
        next_epoch = self.epoch + 1
        # Keep at most one CPU batch and never prefetch across a probability refresh.
        next_due = (pde_gradients or next_epoch % self.config.INACTIVE_PDE_LOG_EVERY == 0
                    or next_epoch % self.config.PLOT_EVERY == 0)
        if (next_due and next_epoch < self.config.EPOCHS
                and next_epoch - self.collocator.last_refresh < self.collocator.refresh
                and (self._next_momentum_batch is None or self._next_momentum_batch[1].done())):
            generator = torch.Generator().manual_seed(self.config.SEED + next_epoch)
            selected = self.collocator.sampleCells(self.config.N_COLLOCATION, generator=generator)
            self._next_momentum_batch = (next_epoch, self._momentum_worker.submit(
                self.collocator.batch, selected, device="cpu"))
        return cells

    def recordResidual(self):
        means = self._last_residual.square().mean(dim=0)
        maxima = self._last_residual.abs().amax(dim=0)
        values = torch.stack((means, means.sqrt(), maxima)).cpu().flatten().tolist()
        keys = ("mom_x", "mom_y", "mom_z", "continuity", "rx_rms", "ry_rms",
                "rz_rms", "rc_rms", "rx_max", "ry_max", "rz_max", "rc_max")
        self.latest_pde_components = dict(zip(keys, values))

    def wakeVorticityLoss(self):
        count = self.config.VORTICITY_POINTS_PER_CASE
        generator = torch.Generator().manual_seed(self.config.SEED + self.epoch)
        inputs, targets, scales = [], [], []
        for points, labels, scale in self.data.vorticity_training:
            idx = torch.randperm(len(points), generator=generator)[:count]
            inputs.append(points[idx])
            targets.append(labels[idx])
            scales.append(scale.expand(len(idx)))
        prediction = streamwiseVorticity(self.model, torch.cat(inputs).to(self.device), create_graph=True)
        error = (prediction - torch.cat(targets).to(self.device)) / torch.cat(scales).to(self.device)
        return smooth_l1_loss(error, torch.zeros_like(error))

    def updateLearningRate(self):
        learning_rate = max(
            self.config.LR_MIN,
            self.initial_lr * 0.5 ** (self.epoch / self.config.LR_DECAY_HALF_LIFE),
        )
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def validate(self, *, capture_wall=False):
        if self._val_source is not self.data.val_indices:
            self._val_source = self.data.val_indices
            self._val_chunks = self.prepareChunks(
                self._val_source, self.data.val_inputs, self.data.val_targets, self._val_chunks,
            )
            self._val_targets = torch.cat([targets for _, _, targets, _ in self._val_chunks])
            self._val_deficit = self.data.val_deficit.to(self.device)
        self.model.eval()
        wall_validation = None
        with torch.no_grad():
            if capture_wall and getattr(self.model, "wall_geometry", None) is not None:
                prediction, global_velocity, gate = map(torch.cat, zip(*(
                    self.model(inputs, return_wall=True, prepared=prepared)
                    for _, inputs, _, prepared in self._val_chunks
                )))
                wall_validation = global_velocity.cpu(), gate.cpu()
            else:
                prediction = torch.cat([self.model(inputs, prepared=prepared)
                                        for _, inputs, _, prepared in self._val_chunks])
            row, extras = validation(
                self.model,
                self.data.val_inputs,
                self._val_targets,
                self._val_deficit,
                epoch=self.epoch,
                prediction=prediction,
            )
            wake = getattr(self.data, "vorticity_validation", ())
            if wake and self.collocator is not None:
                points, targets = map(torch.cat, zip(*wake))
                prediction = streamwiseVorticity(self.model, points.to(self.device), create_graph=False).cpu()
                error = prediction - targets
                self.latest_vorticity_validation = {
                    "relative_l2": float(error.norm() / targets.norm().clamp_min(1e-12)),
                    "rms": float(error.square().mean().sqrt()),
                    "count": len(targets),
                }
        self.model.train()
        self.diagnostics.logValidation(row, extras)
        pred = extras["pred"]
        target = extras["target"]
        field_names = ["u", "v", "w", "p"]
        self.latest_stats = {}
        for i, name in enumerate(field_names):
            pred_i = pred[:, i]
            true_i = target[:, i]

            true_std = true_i.std(unbiased=True)

            self.latest_stats[name] = {
                "pred_mean": float(pred_i.mean()),
                "true_mean": float(true_i.mean()),
                "pred_std": float(pred_i.std(unbiased=True)),
                "true_std": float(true_std),
                "std_ratio": float(
                    pred_i.std(unbiased=True)
                    / true_std.clamp_min(1e-12)
                ),
            }

        self.latest_fields = {name: (pred[:, i], target[:, i],) for i, name in enumerate(field_names)}

        if wall_validation is not None:
            wall_validation = (pred, *wall_validation)
        return row, extras, wall_validation
