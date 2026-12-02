from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import os
from pathlib import Path
from shutil import copyfile
from time import perf_counter, time

import torch
from torch.nn.functional import pad


def cpuSnapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        result = copy(value)
        for key, item in value.items():
            result[key] = cpuSnapshot(item)
        return result
    if isinstance(value, list):
        return [cpuSnapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpuSnapshot(item) for item in value)
    return deepcopy(value)


class CheckpointManager:
    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._pending_save = None

    def latestPath(self):
        return self.save_dir / "checkpoint_latest.pt"

    def previousPath(self):
        return self.save_dir / "checkpoint_previous.pt"

    def pdeStartPath(self):
        return self.save_dir / "checkpoint_pde_start.pt"

    def buildState(self, trainer, epoch, *, include_runtime=True):
        forces = getattr(trainer, "forces", None)
        collocator = trainer.collocator
        state = {
            "epoch": epoch,
            "training_cylinder": getattr(trainer.config, "TRAINING_CYLINDER", None),
            "model_state_dict": cpuSnapshot(trainer.model.state_dict()),
            "rolling_training": cpuSnapshot([rotation.stateDict() for rotation in trainer.data.rolling_training]),
            "momentum_p99": cpuSnapshot(trainer.momentum_p99),
            "plot_bounds": dict(trainer.plot_bounds),
            "history_bounds_ready": trainer.history_bounds_ready,
            "validation_bound_samples": cpuSnapshot(trainer.validation_bound_samples),
            "fixed_validation": True,
            "model_features": {
                "spatial_frequencies": trainer.model.spatial_frequencies,
                "streamwise_frequencies": trainer.model.streamwise_frequencies,
                "velocity_representation": trainer.model.velocity_representation,
                "coordinate_lengths": trainer.model.coordinate_lengths,
            },
            "optimizer_state_dict": cpuSnapshot(trainer.optimizer.state_dict()),
            "scheduler_state_dict": (cpuSnapshot(trainer.scheduler.state_dict())
                                     if trainer.scheduler is not None else None),

            "loss_controller": {
                "lambda_u": trainer.loss_controller.lambda_u,
                "lambda_v": trainer.loss_controller.lambda_v,
                "lambda_w": trainer.loss_controller.lambda_w,
                "lambda_p": trainer.loss_controller.lambda_p,
                "lambda_pde": trainer.loss_controller.lambda_pde,
                "lambda_pde_target": trainer.loss_controller.lambda_pde_target,
                "momentum_objective": getattr(collocator, "momentum_objective", None),
                "collocation_region_quotas": getattr(collocator, "region_quotas", None),
                "status": trainer.loss_controller.status,
                "loss_history": list(trainer.loss_controller.loss_history),
                "pde_grad_ratio": trainer.loss_controller.pde_grad_ratio,
                "gradient_cosine": trainer.loss_controller.gradient_cosine,
                "data_grad_norm": trainer.loss_controller.data_grad_norm,
                "pde_grad_norm": trainer.loss_controller.pde_grad_norm,
                "pde_ratio_cap": trainer.loss_controller.pde_ratio_cap,
                "pde_cosine_gate": trainer.loss_controller.pde_cosine_gate,
                "pde_desired_ratio": trainer.loss_controller.pde_desired_ratio,
            },

            "diagnostics": {
                "trainingHistory": trainer.diagnostics.trainingHistory[:trainer.diagnostics._log_idx].clone(),
                "_log_idx": trainer.diagnostics._log_idx,
                "validationHistory": trainer.diagnostics.validationHistory[:trainer.diagnostics._val_idx].clone(),
                "_val_idx": trainer.diagnostics._val_idx,
                "forces": forces.stateDict() if forces is not None else None,
            },

            "phase": trainer.phase,
        }
        if include_runtime:
            state["diagnostics"]["runtime"] = trainer.diagnostics.runtime.stateDict()
        return state

    def save(self, trainer, epoch):
        self.collectSave(wait=True)
        self.writeState(self.buildState(trainer, epoch))

    def queueSave(self, trainer, epoch):
        self.collectSave(wait=True)
        self.queueState(self.buildState(trainer, epoch))

    def queueState(self, state):
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self._pending_save = self._writer.submit(self.writeState, state)

    def collectSave(self, *, wait=False):
        pending = self._pending_save
        if pending is not None and (wait or pending.done()):
            self._pending_save = None
            return pending.result()

    def close(self):
        try:
            self.collectSave(wait=True)
        finally:
            if self._writer is not None:
                self._writer.shutdown(wait=True)
                self._writer = None

    @staticmethod
    def publishCopy(source, destination):
        temporary = destination.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        try:
            try:
                os.link(source, temporary)
            except OSError:
                copyfile(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def writeState(self, state):
        started = perf_counter()
        latest = self.latestPath()
        temporary = latest.with_suffix(".tmp")
        try:
            torch.save(state, temporary)
            if latest.exists():
                self.publishCopy(latest, self.previousPath())
            temporary.replace(latest)
            if state["loss_controller"]["momentum_objective"] is not None and not self.pdeStartPath().exists():
                self.publishCopy(latest, self.pdeStartPath())
        finally:
            temporary.unlink(missing_ok=True)
        return {"epoch": state["epoch"], "task": "checkpoint_write",
                "seconds": perf_counter() - started, "finished_unix_seconds": time()}

    def load(self, trainer, which="latest"):
        self.collectSave(wait=True)
        path = self.latestPath() if which == "latest" else self.pdeStartPath()
        previous = self.previousPath()
        if not path.exists():
            if which != "latest" or not previous.exists():
                raise FileNotFoundError(path)
            path = previous

        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            if which != "latest" or path == previous or not previous.exists():
                raise
            print(f"Loading previous checkpoint: {previous}")
            state = torch.load(previous, map_location="cpu", weights_only=False)

        expanded = self.prepareSpatialFeatures(trainer, state)
        trainer.model.load_state_dict(state["model_state_dict"])
        trainer.optimizer.load_state_dict(state["optimizer_state_dict"])
        if trainer.scheduler is not None and state["scheduler_state_dict"] is not None:
            trainer.scheduler.load_state_dict(state["scheduler_state_dict"])

        lc = state["loss_controller"]
        trainer.epoch = state["epoch"]
        trainer.startPhysics()
        same_domain = state.get("training_cylinder") == getattr(trainer.config, "TRAINING_CYLINDER", None)
        if same_domain:
            trainer.saved_training_rotation = state.get("rolling_training")
            trainer.momentum_p99 = state.get("momentum_p99", [])
            trainer.plot_bounds = state.get("plot_bounds", {})
            trainer.history_bounds_ready = state.get("history_bounds_ready", False)
            if state.get("fixed_validation"):
                trainer.validation_bound_samples = state.get("validation_bound_samples", [])
            else:
                trainer.plot_bounds = {key: value for key, value in trainer.plot_bounds.items()
                                       if not key.startswith("png/")}
        trainer.loss_controller.lambda_u = lc["lambda_u"]
        trainer.loss_controller.lambda_v = lc["lambda_v"]
        trainer.loss_controller.lambda_w = lc["lambda_w"]
        trainer.loss_controller.lambda_p = lc["lambda_p"]
        trainer.loss_controller.status = lc["status"]
        if (trainer.collocator is not None
                and lc.get("momentum_objective") == trainer.collocator.momentum_objective):
            trainer.loss_controller.lambda_pde = lc["lambda_pde"]
            trainer.loss_controller.lambda_pde_target = lc.get("lambda_pde_target", lc["lambda_pde"])
            trainer.loss_controller.loss_history = lc["loss_history"] if same_domain else []
            for name in ("pde_grad_ratio", "gradient_cosine", "data_grad_norm", "pde_grad_norm",
                         "pde_ratio_cap", "pde_cosine_gate", "pde_desired_ratio"):
                if name in lc:
                    setattr(trainer.loss_controller, name, lc[name])
            if expanded or not same_domain or lc.get("collocation_region_quotas") != trainer.collocator.region_quotas:
                trainer.loss_controller.pde_grad_norm = 0.0
        elif trainer.collocator is not None:
            print("Momentum objective changed; recalibrating the momentum loss weight.")

        diag = state["diagnostics"]
        trainer.diagnostics.runtime.loadStateDict(diag.get("runtime"))
        if same_domain:
            self.loadHistory(trainer, state["epoch"], diag)
            if not state.get("fixed_validation"):
                trainer.diagnostics._val_idx = 0
        else:
            trainer.diagnostics._log_idx = trainer.diagnostics._val_idx = 0
            print("Training cylinder changed; starting new training and validation histories.")
        forces = getattr(trainer, "forces", None)
        if forces is not None:
            forces.loadStateDict(diag.get("forces"), state["epoch"])

        trainer.epoch = state["epoch"] + 1
        trainer.updateLearningRate()

    @staticmethod
    def loadHistory(trainer, epoch, diag):
        from diagnostics import validationCountThrough
        old_history = diag["trainingHistory"]
        history = trainer.diagnostics.trainingHistory
        rows, cols = min(old_history.shape[0], history.shape[0]), min(old_history.shape[1], history.shape[1])
        history[:rows, :cols] = old_history[:rows, :cols]
        history[:rows, cols:] = float("nan")
        trainer.diagnostics._log_idx = min(diag["_log_idx"], history.shape[0])

        old_validation = diag["validationHistory"][:diag["_val_idx"]]
        validation = trainer.diagnostics.validationHistory
        rows = old_validation.shape[0]
        remaining = max(0, validationCountThrough(trainer.config.EPOCHS - 1, trainer.config)
                        - validationCountThrough(epoch, trainer.config))
        if rows + remaining > len(validation):
            validation = validation.new_zeros((rows + remaining, validation.shape[1]))
            trainer.diagnostics.validationHistory = validation
        cols = min(old_validation.shape[1], validation.shape[1])
        validation[:rows, :cols] = old_validation[:rows, :cols]
        trainer.diagnostics._val_idx = rows
    @staticmethod
    def prepareSpatialFeatures(trainer, state):
        saved_features = state.get("model_features")
        if (saved_features is None or
                saved_features.get("velocity_representation") != trainer.model.velocity_representation):
            raise ValueError("Checkpoint velocity representation differs from the model")
        if tuple(saved_features.get("coordinate_lengths", ())) != trainer.model.coordinate_lengths:
            raise ValueError("Checkpoint reference lengths differ from the configured model")
        if tuple(saved_features["spatial_frequencies"]) != trainer.model.spatial_frequencies:
            raise ValueError("Checkpoint spatial frequencies differ from config")
        saved_streamwise = tuple(saved_features.get("streamwise_frequencies", ()))
        current_streamwise = trainer.model.streamwise_frequencies
        if current_streamwise[:len(saved_streamwise)] != saved_streamwise:
            raise ValueError("Resume only supports appending streamwise frequencies")

        extra_columns = 2 * (len(current_streamwise) - len(saved_streamwise))
        if extra_columns:
            CheckpointManager.padInputColumns(trainer, state, "input_layer.weight",
                                              trainer.model.input_layer.weight, extra_columns)
            print(f"Expanded checkpoint with streamwise Fourier bands {current_streamwise[len(saved_streamwise):]}")

        weights = state["model_state_dict"]
        wall_weight = weights.get("wall_layers.0.weight")
        expanded_wall = (trainer.model.wall_geometry is not None and wall_weight is not None
                         and wall_weight.shape[1] in (9, 12, 13, 15) and trainer.model.wall_layers[0].in_features == 16)
        if expanded_wall:
            CheckpointManager.padInputColumns(trainer, state, "wall_layers.0.weight",
                                              trainer.model.wall_layers[0].weight, 16 - wall_weight.shape[1])
            print("Expanded checkpoint with missing wall geometry inputs")
        return bool(extra_columns or expanded_wall)

    @staticmethod
    def padInputColumns(trainer, state, name, weight, extra_columns):
        weights = state["model_state_dict"]
        weights[name] = pad(weights[name], (0, extra_columns))
        optimizer = state["optimizer_state_dict"]
        weight_id = next(saved_id
                         for current, saved in zip(trainer.optimizer.param_groups, optimizer["param_groups"])
                         for parameter, saved_id in zip(current["params"], saved["params"])
                         if parameter is weight)
        moments = optimizer["state"].get(weight_id, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in moments:
                moments[key] = pad(moments[key], (0, extra_columns))

    def hasCheckpoint(self, which="latest"):
        if which == "latest":
            return self.latestPath().exists() or self.previousPath().exists()
        return self.pdeStartPath().exists()
