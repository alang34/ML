"""Build bounded chart data from existing diagnostics without rendering figures."""

import numpy as np

from diagnostics import LogCol, ValLogCol
from runtimeTiming import RUNTIME_COLUMNS


HISTORY_EPOCHS = 20_000


def chart(title, x_label, y_label, *, x_log=False, y_log=False):
    return dict(title=title, x_label=x_label, y_label=y_label, x_log=x_log, y_log=y_log, series=[])


def series(panel, label, x, y, *, lower=None, upper=None):
    x, y = np.asarray(x), np.asarray(y)
    measured = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if not len(measured):
        return
    if len(x) > 480:
        # Retain extrema within each block and preserve any gaps between retained points.
        blocks = np.array_split(measured, min(220, len(measured)))
        chosen = [0, len(x) - 1]
        for block in blocks:
            chosen.extend((block[np.argmin(y[block])], block[np.argmax(y[block])]))
        indices = np.unique(chosen)
        if len(measured) != len(x):
            finite = np.isfinite(y)
            gaps = np.flatnonzero(finite[:-1] & ~finite[1:]) + 1
            indices = np.unique(np.r_[indices, gaps[::max(1, (len(gaps) + 219) // 220)]])
    else:
        indices = slice(None)
    item = dict(label=label, x=x[indices].tolist(), y=y[indices].tolist())
    if lower is not None:
        item.update(lower=np.asarray(lower)[indices].tolist(), upper=np.asarray(upper)[indices].tolist())
    panel["series"].append(item)


def lowerBounds(groups):
    bounds = {}
    for key, panels in groups.items():
        for panel in panels:
            means = []
            for line in panel["series"]:
                values = np.asarray(line.get("lower", line["y"]))
                usable = np.isfinite(values)
                if panel["y_log"]:
                    usable &= values > 0
                if usable.any():
                    measured = values[usable]
                    means.append(float(measured.mean() if panel["x_label"] == "Epoch" else measured.min()))
            if means:
                bounds[f"{key}/{panel['title']}"] = min(means)
    return bounds


def applyLowerBounds(groups, bounds):
    for key, panels in groups.items():
        for panel in panels:
            panel["y_lower"] = bounds.get(f"{key}/{panel['title']}")


def validationBias(pred, target):
    order = np.argsort(target)
    bins = np.array_split(order, min(20, len(order)))
    error = pred - target
    centers = [np.median(target[group]) for group in bins]
    low, mid, high = np.array([np.percentile(error[group], (10, 50, 90)) for group in bins]).T
    return centers, low, mid, high


def diagnosticCharts(trainer, residuals):
    """Build validation scatter plots and binned spatial projections."""
    lengths = np.asarray((trainer.model.coordinate_lengths[0], *([trainer.model.coordinate_lengths[1]] * 2)))
    positions = trainer.data.val_inputs[:, :3].numpy() * lengths
    cylinder = trainer.data.training_cylinder
    bounds = (np.array(((cylinder[0], -cylinder[2], -cylinder[2]),
                        (cylinder[1], cylinder[2], cylinder[2]))) if cylinder is not None else
              np.stack((trainer.data._all_inputs[:, :3].amin(0).numpy(),
                        trainer.data._all_inputs[:, :3].amax(0).numpy())) * lengths)
    walls = [faces[:, :3].numpy() * lengths for group, faces, _ in getattr(trainer.boundaries, "groups", ()) if group == "wall"]
    wall = np.concatenate(walls) if walls else np.empty((0, 3))
    wall = wall[::max(1, (len(wall) + 2199) // 2200)]
    planes = ((0, 1), (0, 2), (1, 2))

    def maps(points, values, limits, title, *, rms=False, hotspots=None):
        result = []
        for i, j in planes:
            edges = (np.linspace(*limits[:, i], 81), np.linspace(*limits[:, j], 61))
            valid = np.isfinite(values) & np.isfinite(points[:, i]) & np.isfinite(points[:, j])
            coords = (points[valid, i], points[valid, j])
            count = np.histogram2d(*coords, bins=edges)[0]
            total = np.histogram2d(*coords, bins=edges, weights=values[valid] ** 2 if rms else values[valid])[0]
            mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
            if rms:
                mean = np.sqrt(mean)
            panel = chart(f"{title} · {'xyz'[i].upper()}{'xyz'[j].upper()}", f"{'xyz'[i]} (m)", f"{'xyz'[j]} (m)")
            panel.update(kind="heatmap", x_range=limits[:, i].tolist(), y_range=limits[:, j].tolist(),
                         values=mean.T.tolist(), outline=wall[:, [i, j]].tolist(),
                         hotspots=hotspots[:, [i, j]].tolist() if hotspots is not None else [],
                         scale="linear" if rms else "log")
            result.append(panel)
        finite_values = np.concatenate([np.asarray(p["values"])[np.isfinite(p["values"])] for p in result])
        top = float(np.percentile(finite_values, 98) if rms else finite_values.max()) if len(finite_values) else 0.0
        for panel in result:
            panel["color_max"] = top if top > 0 else 1.0
        return result

    parity, fields = [], []
    for name, (pred, target) in trainer.latest_fields.items():
        pred, target = pred.numpy(), target.numpy()
        low, high = min(pred.min(), target.min()), max(pred.max(), target.max())
        ss_tot = np.square(target - target.mean()).sum()
        r2 = 1 - np.square(pred - target).sum() / ss_tot if ss_tot > 1e-12 else np.nan
        selected = np.random.default_rng(0).choice(len(target), min(5000, len(target)), replace=False)
        panel = chart(f"{name} parity", "CFD truth", "PINN prediction")
        panel["series"] = [dict(label=f"R² = {r2:.4f}", x=target[selected].tolist(), y=pred[selected].tolist(), points=True),
                           dict(label="Ideal", x=[float(low), float(high)], y=[float(low), float(high)])]
        parity.append(panel)
        x, low, mid, high = validationBias(pred, target)
        panel = chart(f"{name} signed error vs CFD value", "CFD value", "PINN − CFD")
        series(panel, "Median · P10–P90", x, mid, lower=low, upper=high)
        parity.append(panel)
        fields.extend(maps(positions, pred - target, bounds, f"{name} RMSE (scaled field)", rms=True))

    residual_maps = []
    if residuals is not None:
        centers, residual = (value.numpy() for value in residuals)
        magnitude = np.linalg.norm(residual[:, :3], axis=1)
        residual_maps = maps(centers, magnitude, bounds, "Mean momentum residual")
        if len(wall):
            finite = np.isfinite(magnitude)
            hot = (centers[finite & (magnitude >= np.percentile(magnitude[finite], 99)) & (magnitude > 0)]
                   if finite.any() else centers[:0])
            low, high = wall.min(axis=0), wall.max(axis=0)
            span = np.maximum(high - low, .01 * (bounds[1] - bounds[0]))
            detail = np.stack((np.maximum(bounds[0], low - span * [.2, 1.5, 1.5]),
                               np.minimum(bounds[1], high + span * [1.2, 1.5, 1.5])))
            residual_maps.extend(maps(centers, magnitude, detail, "Momentum residual · rocket and wake detail", hotspots=hot))
    return dict(epoch=trainer.epoch, groups=dict(parity=parity, field_maps=fields, residual_maps=residual_maps))


def recordValidationBounds(trainer):
    samples = trainer.validation_bound_samples
    first_epoch = int(trainer.diagnostics.trainingHistory[0, LogCol.EPOCH])
    if samples and trainer.epoch >= first_epoch + 50:
        return
    current = {}
    for name, (prediction, target) in trainer.latest_fields.items():
        pred, truth = prediction.numpy(), target.numpy()
        _, low, _, _ = validationBias(pred, truth)
        current[f"png/parity/{name}"] = float(min(pred.min(), truth.min()))
        current[f"png/bias/{name}"] = float(min(0, low.min()))
    samples.append(current)
    for key in current:
        trainer.plot_bounds[key] = float(np.mean([row[key] for row in samples]))


def recordMomentumSnapshot(trainer, residual):
    array = residual.numpy()
    norm = np.linalg.norm(array[:, :3], axis=1)
    collocator = trainer.collocator
    regions = ("Fin <1 mm", "Fin 1 mm–10 cm", "Near body", "Wake core", "Outer")
    values = {}
    offset = 0
    for i, (case, pool) in enumerate(zip(trainer.config.CASE_FILES, collocator.pools)):
        size = len(pool[3]) - 1
        case_norm = norm[offset:offset + size]
        offset += size
        groups = (zip(regions, collocator.regions[i]) if collocator.region_quotas is not None
                  else (("All cells", np.arange(size)),))
        for label, group in groups:
            norms = case_norm[np.asarray(group)]
            norms = norms[np.isfinite(norms)]
            if len(norms):
                values[f"{case['u_ref']:g} m/s · {label}"] = float(np.percentile(norms, 99))
    trainer.momentum_p99.append((trainer.epoch, values))
    tail = chart("Fixed collocation pool residual tails", "Absolute scaled residual",
                 "Share at or above (%)", x_log=True, y_log=True)
    for label, column in zip(("x momentum", "y momentum", "z momentum", "Continuity"), array.T):
        absolute = np.sort(np.abs(column[np.isfinite(column)]))
        positive = absolute > 0
        if positive.any():
            percent = 100 * np.arange(len(absolute), 0, -1) / len(absolute)
            series(tail, label, absolute[positive], percent[positive])
    trainer.momentum_tail = tail


def fromColumns(title, unit, epochs, columns, *, log=False):
    panel = chart(title, "Epoch", unit, y_log=log)
    for label, values in columns:
        series(panel, label, epochs, values)
    return panel


def forceCharts(forces, first, last):
    result = {name: [] for name in ("force_history", "force_monitor", "force_delta")}
    if forces is None or not forces.count:
        return result
    epochs = forces.epochs[:forces.count].numpy()
    keep = (epochs >= first) & (epochs <= last)
    epochs = epochs[keep]
    data = (forces.history[:forces.count][keep] / forces.force_scale[None, :, None, None]).numpy()
    for component, name in enumerate(("Drag Cᴅ (+x)", "Lift Cʟ (+z)", "Total force Cꜰ")):
        values = data[:, :, 0, component]
        panel = chart(name + " history · median and P10–P90", "Epoch", "Coefficient")
        blocks = np.array_split(np.arange(len(epochs)), min(len(epochs), 240)) if len(epochs) else []
        histories = list(zip(forces.case_labels, values.T))
        if values.shape[1] == 2:
            histories.append(("Case 2 − case 1", values[:, 1] - values[:, 0]))
        for label, y in histories:
            if blocks:
                quantiles = [np.percentile(y[b][np.isfinite(y[b])], [10, 50, 90])
                             if np.isfinite(y[b]).any() else [np.nan] * 3 for b in blocks]
                low, mid, high = np.asarray(quantiles).T
                series(panel, label, [np.median(epochs[b]) for b in blocks], mid, lower=low, upper=high)
        result["force_history"].append(panel)
        for group, field in (("force_monitor", 0), ("force_delta", 2)):
            panel = chart(name + (" change · paired 95% interval" if field else " · estimate and 95% interval"),
                          "Epoch", "Coefficient")
            y, interval = data[:, :, field, component], data[:, :, field + 1, component]
            rows = list(zip(forces.case_labels, y.T, interval.T))
            if y.shape[1] > 1:
                rows.append(("Equal-case mean", y.mean(axis=1), np.linalg.norm(interval, axis=1) / y.shape[1]))
            for label, center, spread in rows:
                low = center - spread
                if component == 2 and field == 0:
                    low = np.maximum(low, 0)
                series(panel, label, epochs, center, lower=low, upper=center + spread)
            if field and y.shape[1] == 2:
                series(panel, "Case 2 − case 1", epochs, y[:, 1] - y[:, 0])
            result[group].append(panel)
    return result


def historyCharts(trainer, hardware=(), *, early=False):
    diag = trainer.diagnostics
    last = min(trainer.epoch, int(diag.trainingHistory[diag._log_idx - 1, LogCol.EPOCH])) if diag._log_idx else 0
    train = diag.trainingHistory[:diag._log_idx].numpy()
    first = max(int(train[0, LogCol.EPOCH]) if len(train) else 0, last - HISTORY_EPOCHS + 1)
    start = int(train[0, LogCol.EPOCH]) if len(train) else 0
    if early:
        first, last = start, start + 49
    train = train[np.searchsorted(train[:, LogCol.EPOCH], first):np.searchsorted(train[:, LogCol.EPOCH], last, side="right")]
    val = diag.validationHistory[:diag._val_idx].numpy()
    val = val[np.searchsorted(val[:, ValLogCol.EPOCH], first):np.searchsorted(val[:, ValLogCol.EPOCH], last, side="right")]
    x = train[:, LogCol.EPOCH]
    total = train[:, LogCol.TOTAL_LOSS]
    weight = train[:, LogCol.LAMBDA_PDE]
    momentum = np.where(weight == 0, 0, train[:, LogCol.PDE_LOSS] * weight)
    slip = train[:, LogCol.WEIGHTED_BOUNDARY_LOSS]
    pressure = train[:, LogCol.WEIGHTED_WALL_PRESSURE_LOSS]
    wall = slip + pressure + train[:, LogCol.LEGACY_WALL_LOSS]
    vorticity = train[:, LogCol.WEIGHTED_VORTICITY_LOSS]
    names = ("u", "v", "w", "p")
    fields = train[:, LogCol.U_LOSS:LogCol.P_LOSS + 1]
    vx = val[:, ValLogCol.EPOCH]
    optimization = [
        fromColumns("Training objectives", "Loss", x, [("Total", total),
                    ("Scaled data", train[:, LogCol.SCALED_DATA_LOSS]),
                    ("Near-wall correction", train[:, LogCol.NEAR_WALL_LOSS]),
                    ("Weighted momentum", momentum), ("Wall constraints", wall),
                    ("Weighted wake vorticity", vorticity)], log=True),
        fromColumns("Raw component losses", "Loss", x, [*zip(names, fields.T), ("Sum", fields.sum(axis=1))], log=True),
        fromColumns("Wall constraint contributions", "Weighted loss", x, [("No-slip", slip), ("Pressure", pressure)], log=True),
        fromColumns("Fixed holdout field error", "Relative L2 (%)", vx, zip(names, 100 * val[:, 1:5].T)),
        fromColumns("Error by streamwise deficit", "Mean error norm", vx,
                    zip(("High deficit", "Low deficit", "Pooled"), val[:, 5:8].T)),
        fromColumns("Validation error contrast", "High / low deficit error", vx, [("Ratio",
                    np.divide(val[:, 5], val[:, 6], out=np.full(len(val), np.nan), where=val[:, 6] > 0))]),
    ]
    data_norm = train[:, LogCol.DATA_GRAD_NORM]
    ratio = np.divide(train[:, LogCol.PDE_GRAD_NORM] * weight, data_norm,
                      out=np.full(len(weight), np.nan), where=data_norm > 0)
    physics = [
        fromColumns("Momentum loss trend", "Signed slope", x, [("Slope", train[:, LogCol.SLOPE])]),
        fromColumns("Momentum weight", "Weight", x, [("Applied weight", weight)], log=True),
        fromColumns("Momentum gradient influence", "Gradient norm ratio", x, [("Weighted / data", ratio),
                    ("Controller target", train[:, LogCol.TARGET_GRAD_RATIO]),
                    ("Target cap", np.full(len(x), trainer.config.PDE_MAX_GRAD_RATIO))]),
        fromColumns("Gradient alignment", "Cosine", x, [("Smoothed cosine", train[:, LogCol.GRAD_COSINE])]),
    ]
    tail = chart("Latest batch residual exceedance", "Absolute scaled residual", "Values at or above",
                 x_log=True, y_log=True)
    if trainer._last_residual is not None:
        residual = trainer._last_residual.detach().abs().cpu().numpy().ravel()
        residual = np.sort(residual[np.isfinite(residual) & (residual > 0)])
        series(tail, "Residual components", residual, np.arange(len(residual), 0, -1))
    physics.append(tail)
    monitor = [
        fromColumns("Residual RMS on training batches", "Scaled residual RMS", x,
                    zip(("x momentum", "y momentum", "z momentum", "Continuity"),
                        train[:, LogCol.MOM_X:LogCol.CONT + 1].T), log=True),
        fromColumns("Unweighted momentum loss", "Loss and spread", x,
                    [("Sampled batches", train[:, LogCol.PDE_LOSS]), ("Rolling mean", train[:, LogCol.MEAN]),
                     ("Rolling standard deviation", train[:, LogCol.STD]),
                     ("Rolling variance", train[:, LogCol.STD] ** 2)], log=True),
    ]
    if getattr(trainer, "momentum_tail", None) is not None:
        monitor.append(trainer.momentum_tail)
    p99 = chart("P99 momentum norm by region", "Epoch", "P99 scaled momentum norm", y_log=True)
    history = [(epoch, values) for epoch, values in getattr(trainer, "momentum_p99", ())
               if first <= epoch <= last]
    for label in dict.fromkeys(label for _, values in history for label in values):
        series(p99, label, [epoch for epoch, _ in history],
               [values.get(label, np.nan) for _, values in history])
    monitor.append(p99)
    return dict(epoch=last, first_epoch=first, groups=dict(
        optimization=optimization, physics_details=physics, physics_monitor=monitor,
        runtime=runtimeCharts(diag.runtime, first, hardware, last),
        **forceCharts(trainer.forces, first, last),
    ))


def runtimeCharts(runtime, first, hardware, last):
    all_rows = runtime.rows[:runtime.count].numpy()
    if not len(all_rows):
        return []
    epochs = all_rows[:, 0]
    rows = all_rows[np.searchsorted(epochs, first):np.searchsorted(epochs, last, side="right")]
    columns = dict(zip(RUNTIME_COLUMNS, rows.T))
    x = columns["epoch"]
    elapsed = columns["unix_seconds"] - (all_rows[0, 1] - all_rows[0, 4])
    active = columns["active_seconds"]
    sessions = columns["session"]
    iteration = columns["iteration_seconds"]
    prepare = columns["momentum_prepare_seconds"]
    momentum = columns["momentum_batch_seconds"]
    rates = np.full(len(x), np.nan)
    smooth = np.full(len(x), np.nan)
    median = np.full(len(x), np.nan)
    p90 = np.full(len(x), np.nan)
    for session in np.unique(sessions):
        i = np.flatnonzero(sessions == session)
        steps = np.arange(len(i))
        left = np.maximum(0, steps - 100)
        prefix = np.r_[0, np.cumsum(iteration[i])]
        smooth[i] = (prefix[steps + 1] - prefix[left]) / (steps + 1 - left)
        rates[i[1:]] = (steps - left)[1:] / np.maximum((active[i] - active[i[left]])[1:], 1e-12)
        for start in range(0, len(i), 500):
            block = i[start:start + 500]
            midpoint = block[len(block) // 2]
            median[midpoint], p90[midpoint] = np.percentile(columns["train_step_seconds"][block], (50, 90))

    def costs(terms):
        return [(label, np.where(columns[key] > 0, columns[key], np.nan)) for key, label in terms]

    columns["momentum_evaluation"] = np.where(np.isfinite(prepare), np.maximum(0, momentum - prepare), momentum)
    panels = [
        fromColumns("Training-loop wall time", "Seconds / epoch", x, [("Individual epochs", iteration), ("Moving mean", smooth)], log=True),
        fromColumns("Training-loop phases", "Seconds", x, [("Train step", columns["train_step_seconds"]),
                    *costs((("validation_seconds", "Validation"), ("plot_capture_seconds", "Plot capture"),
                            ("status_seconds", "Status"), ("checkpoint_capture_seconds", "Checkpoint capture")))], log=True),
        fromColumns("Selected train-step costs", "Seconds", x,
                    costs((("pool_rescore_seconds", "Pool rescoring"), ("momentum_prepare_seconds", "Momentum assembly"),
                           ("momentum_evaluation", "Momentum evaluation"), ("force_seconds", "Force diagnostics"),
                           ("pde_gradient_seconds", "PDE gradient check"), ("objective_gradient_seconds", "Objective gradients"))), log=True),
        fromColumns("Elapsed time", "Hours", x, [("Calendar", elapsed / 3600), ("Active", active / 3600)]),
        fromColumns("Throughput", "Epochs / second", x, [("Recent throughput", rates)]),
    ]
    for label, values in (("Train step median · 500 epochs", median), ("Train step P90 · 500 epochs", p90)):
        measured = np.isfinite(values)
        series(panels[1], label, x[measured], values[measured])
    panel = chart("Background jobs", "Epoch", "Seconds / job", y_log=True)
    for task, label in (("plot_render", "Plot render"), ("plot_publish", "Plot publish"), ("checkpoint_write", "Checkpoint write")):
        events = [event for event in runtime.events if event["task"] == task and first <= event["epoch"] <= last]
        series(panel, label, [e["epoch"] for e in events], [e["seconds"] for e in events])
    panels.append(panel)
    for title, unit, metrics in (
        ("System utilization", "%", (("gpu", "GPU snapshot"), ("cpu", "CPU interval average"))),
        ("GPU memory in use", "GiB", (("gpu_memory", "GPU memory"),)),
        ("System swap", "MiB/s", (("Swapins", "Swap in"), ("Swapouts", "Swap out"))),
    ):
        panel = chart(title, "Epoch", unit)
        for key, label in metrics:
            points = [(row["epoch"], row[key]) for row in hardware
                      if first <= row["epoch"] <= last and row.get(key) is not None]
            if points:
                series(panel, label, *zip(*points))
        if panel["series"]:
            panels.append(panel)
    return panels


def binned(panel, label, coordinate, values, edges, *, rms=True):
    bins = np.searchsorted(edges, coordinate, side="right") - 1
    values = np.asarray(values)
    valid = (bins >= 0) & (bins < len(edges) - 1) & np.isfinite(values)
    count = np.bincount(bins[valid], minlength=len(edges) - 1)
    weights = values[valid]
    sums = np.bincount(bins[valid], weights=weights ** 2 if rms else weights, minlength=len(count))
    mean = np.divide(sums, count, out=np.full(len(count), np.nan), where=count > 0)
    centers = np.sqrt(edges[:-1] * edges[1:]) if panel["x_log"] else (edges[:-1] + edges[1:]) / 2
    series(panel, label, centers, np.sqrt(mean) if rms else mean)


def wallCharts(trainer, validation, surfaces):
    data = trainer.data
    length = trainer.model.coordinate_lengths[0]
    pred, base, _ = (value.numpy() for value in validation)
    pred, target = pred[:, :3], data.val_targets[:, :3].numpy()
    delta = pred - base
    x = data.val_inputs[:, 0].numpy() * length
    speed = data.val_inputs[:, 3].numpy() * data.u_ref_scale
    profiles, surface = [], []
    if data.val_wall_distance is not None:
        distance = data.val_wall_distance.numpy() * 1000
        edges = np.geomspace(.03, 150, 16)
        for case in trainer.config.CASE_FILES:
            case_speed = case["u_ref"]
            case_mask = np.isclose(speed, case_speed)
            for region, mask in (("Nose", x < .5), ("Body", (x >= .5) & (x < 3)),
                                 ("Aft / fins", (x >= 3) & (x <= case["wake_start_x"]))):
                panel = chart(f"{case_speed:g} m/s · {region}", "Wall distance (mm)", "Velocity RMS / Uref", x_log=True)
                selected = case_mask & mask
                for label, values in (("Combined error", pred - target), ("Global error", base - target), ("Correction", delta)):
                    binned(panel, label, distance[selected], np.linalg.norm(values[selected], axis=1), edges)
                profiles.append(panel)
            panel = chart(f"{case_speed:g} m/s · Streamwise profile", "Wall distance (mm)", "Mean u / Uref", x_log=True)
            selected = case_mask & (x < case["wake_start_x"])
            for label, values in (("CFD", target), ("Combined", pred), ("Global", base), ("Correction", delta)):
                binned(panel, label, distance[selected], values[selected, 0], edges, rms=False)
            profiles.append(panel)
    for sample, wall, global_only, gradient, global_gradient in surfaces:
        normal = sample[:, 4:7].numpy()
        wall_x = sample[:, 0].numpy() * length
        edges = np.linspace(wall_x.min(), wall_x.max() + 1e-5, 20)
        case_speed = float(sample[0, 3]) * data.u_ref_scale
        panels = [chart(f"{case_speed:g} m/s · {name}", "x (m)", units) for name, units in
                  (("Normal slip", "RMS / Uref"), ("Tangential slip", "RMS / Uref"),
                   ("Wall-normal slope of tangential velocity", "RMS (1/m), normalized by Uref"))]
        target = sample[:, 7:10].numpy()
        wall, base = wall[:, :3].numpy(), global_only.numpy()
        grad, base_grad = gradient.numpy(), global_gradient.numpy()
        for label, velocity, slopes in (("Combined", wall - target, grad), ("Global", base - target, base_grad),
                                         ("Correction", wall - base, grad - base_grad)):
            normal_slip = (velocity * normal).sum(axis=1)
            tangent = velocity - normal_slip[:, None] * normal
            slope = (slopes @ normal[..., None]).squeeze(-1)
            slope -= (slope * normal).sum(axis=1, keepdims=True) * normal
            for panel, values in zip(panels, (normal_slip, np.linalg.norm(tangent, axis=1), np.linalg.norm(slope, axis=1))):
                binned(panel, label, wall_x, values, edges)
        surface.extend(panels)
    return dict(epoch=trainer.epoch, groups=dict(wall_profiles=profiles, wall_surface=surface))
