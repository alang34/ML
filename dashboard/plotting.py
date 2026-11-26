import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter
from diagnostics import LogCol, ValLogCol


def renderTrainingMonitor(diagnoser, save_path, residual, latest_fields, *,
                            residual_snapshot=None, boundaries=None):
    data = diagnoser._filled()
    if data.shape[0] == 0:
        return

    epochs = data[:, LogCol.EPOCH]
    val_data = diagnoser._filledVal()

    show_detail = residual_snapshot is not None and any(
        group == "wall" for group, _, _ in getattr(boundaries, "groups", ())
    )
    fig = plt.figure(figsize=(20, 32 if show_detail else 28))
    grid = fig.add_gridspec(8 if show_detail else 7, 3)
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)]
                     for row in range(5)])
    sampling_grid = grid[5, :].subgridspec(1, 4, wspace=.4)
    sampling_axes = [fig.add_subplot(sampling_grid[0, col]) for col in range(4)]
    projection_grid = grid[6:, :].subgridspec(2 if show_detail else 1, 4,
                                              width_ratios=(1, 1, 1, .04), wspace=.27)
    projection_axes = [fig.add_subplot(projection_grid[0, col]) for col in range(3)]
    detail_axes = [fig.add_subplot(projection_grid[1, col]) for col in range(3)] if show_detail else []
    projection_colorbar = fig.add_subplot(projection_grid[:, 3])

    ax = axes[0, 0]
    ax.plot(epochs, data[:, LogCol.U_LOSS] + data[:, LogCol.V_LOSS] + data[:, LogCol.W_LOSS] + data[:,LogCol.P_LOSS], label="data (raw)")
    weighted_pde = data[:, LogCol.LAMBDA_PDE] * data[:, LogCol.PDE_LOSS]
    weighted_boundary = data[:, LogCol.WEIGHTED_BOUNDARY_LOSS]
    weighted_vorticity = data[:, LogCol.WEIGHTED_VORTICITY_LOSS]
    ax.plot(epochs, data[:, LogCol.TOTAL_LOSS] - weighted_pde - weighted_boundary - weighted_vorticity,
            label="data (scaled objective)")
    ax.plot(epochs, weighted_boundary, label="boundary (weighted)")
    if weighted_vorticity.any():
        ax.plot(epochs, weighted_vorticity, label="wake vorticity (weighted)")
    ax.plot(epochs, data[:, LogCol.PDE_LOSS], label="pde (raw)")
    ax.plot(epochs, weighted_pde, label="pde (weighted)")
    ax.plot(epochs, data[:, LogCol.TOTAL_LOSS], label="total (optimized)")
    ax.set_yscale("log"); ax.set_title("Training objectives"); ax.set_xlabel("epoch"); ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, data[:, LogCol.U_LOSS], label="u")
    ax.plot(epochs, data[:, LogCol.V_LOSS], label="v")
    ax.plot(epochs, data[:, LogCol.W_LOSS], label="w")
    ax.plot(epochs, data[:, LogCol.P_LOSS], label="p")
    ax.plot(epochs, data[:, LogCol.PDE_LOSS], label = "pde (raw)")
    ax.plot(epochs, data[:, LogCol.PDE_LOSS]*data[:, LogCol.LAMBDA_PDE], label = "pde (weighted)")
    ax.set_yscale("log"); ax.set_title("Component data losses"); ax.set_xlabel("epoch"); ax.legend()

    ax = axes[0, 2]
    ax.plot(epochs, data[:, LogCol.LAMBDA_U], label="lambda_u")
    ax.plot(epochs, data[:, LogCol.LAMBDA_V], label="lambda_v")
    ax.plot(epochs, data[:, LogCol.LAMBDA_W], label="lambda_w")
    ax.plot(epochs, data[:, LogCol.LAMBDA_P], label="lambda_p")
    ax.plot(epochs, data[:, LogCol.LAMBDA_PDE], label="lambda_pde")
    ax.set_yscale("log"); ax.set_title("Adaptive lambdas"); ax.set_xlabel("epoch"); ax.legend()

    ax = axes[1, 0]
    ax.plot(epochs, data[:, LogCol.COV], label="cov")
    ax.plot(epochs, data[:, LogCol.STD], label="std")
    ax.plot(epochs, data[:, LogCol.MEAN], label="mean")
    ax.plot(epochs, data[:, LogCol.SLOPE], label="slope")
    mean = data[:, LogCol.MEAN]
    relative_slope = np.divide(data[:, LogCol.SLOPE], mean, out=np.zeros_like(mean), where=mean != 0)
    ax.plot(epochs, relative_slope, label="slope/mean")
    ax.set_yscale("log")
    ax.set_title("PDE residual stability; Avg over last 20: ")
    ax.set_xlabel("epoch")
    ax.legend()

    ax = axes[1, 1]
    if val_data.shape[0] > 0:
        vepochs = val_data[:, ValLogCol.EPOCH]
        ax.plot(vepochs, val_data[:, ValLogCol.L2_U], label=f"u ({val_data[-1, ValLogCol.L2_U]*100:.1f}%)")
        ax.plot(vepochs, val_data[:, ValLogCol.L2_V], label=f"v ({val_data[-1, ValLogCol.L2_V]*100:.1f}%)")
        ax.plot(vepochs, val_data[:, ValLogCol.L2_W], label=f"w ({val_data[-1, ValLogCol.L2_W]*100:.1f}%)")
        ax.plot(vepochs, val_data[:, ValLogCol.L2_P], label=f"p ({val_data[-1, ValLogCol.L2_P]*100:.1f}%)")
        ax.set_yscale("log"); ax.legend()
    ax.set_title("Validation relative L2"); ax.set_xlabel("epoch")

    ax = axes[1, 2]
    if val_data.shape[0] > 0:
        vepochs = val_data[:, ValLogCol.EPOCH]
        ax.plot(vepochs, val_data[:, ValLogCol.WAKE_ERROR], label="wake")
        ax.plot(vepochs, val_data[:, ValLogCol.FREESTREAM_ERROR], label="freestream")
        ax.set_yscale("log"); ax.legend()
    ax.set_title(f"Wake vs. freestream error; ({val_data[-1, ValLogCol.WAKE_ERROR]/val_data[-1, ValLogCol.FREESTREAM_ERROR]}) is the W/F ratio"); ax.set_xlabel("epoch")
    
    max_points = 5000
    
    ax = axes[2, 0]
    latest_val_extras = diagnoser.latest_val_extras
    pairs = (latest_val_extras["error_deficit_pairs"].detach().cpu().numpy())
    if len(pairs) > max_points:
        pairs = pairs[np.random.choice(len(pairs), max_points, replace=False)]
    ax.scatter(pairs[:, 0],pairs[:, 1],s=1,alpha=0.25,rasterized=True,)
    ax.set_yscale("log")
    ax.set_xlabel("Velocity deficit")
    ax.set_ylabel("Prediction error")
    ax.set_title("Prediction Error vs. Velocity Deficit")
    ax.grid(alpha=0.3)
    
    ax = axes[2,1]
    mag = residual.detach().abs().cpu().numpy().flatten()
    mag = mag[mag > 0]
    if mag.size:
        mag.sort()
        ax.step(mag, np.arange(mag.size, 0, -1), where="post", linewidth=1)
        for percentile in (50, 90, 99):
            value = np.percentile(mag, percentile)
            ax.axvline(value, linestyle="--", linewidth=0.8, label=f"P{percentile}: {value:.2g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|PDE residual|")
    ax.set_ylabel("number of residuals at or above magnitude")
    ax.set_title("PDE residual exceedance")
    ax.grid(which="both", alpha=0.2)
    if mag.size: ax.legend()
    
    ax = axes[2,2]
    saveParityPlots(latest_fields, "u", ax)
    
    ax = axes[3,0]
    saveParityPlots(latest_fields, "v", ax)
    
    ax = axes[3,1]
    saveParityPlots(latest_fields, "w", ax)
    
    ax = axes[3,2]
    saveParityPlots(latest_fields, "p", ax)
    
    ax = axes[4,0]
    cosine = data[:, LogCol.GRAD_COSINE]
    ax.plot(epochs, cosine, label=f"EMA cosine ({cosine[-1]:.3g})")
    ax.axhline(0.1, color="green", linestyle="--", label="increase threshold")
    ax.axhline(-0.05, color="red", linestyle="--", label="decrease threshold")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_title("Data/PDE gradient alignment"); ax.set_xlabel("epoch"); ax.set_ylim(-1.05, 1.05); ax.legend()

    ax = axes[4,1]
    data_norm, pde_norm = data[:, LogCol.DATA_GRAD_NORM], data[:, LogCol.PDE_GRAD_NORM]
    weighted_norm = pde_norm * data[:, LogCol.LAMBDA_PDE]
    ax.plot(epochs, data_norm, label="data gradient")
    ax.plot(epochs, pde_norm, label="raw PDE gradient")
    ax.plot(epochs, weighted_norm, label="weighted PDE gradient")
    ax.set_yscale("symlog", linthresh=1e-12); ax.set_title("Objective gradient norms"); ax.set_xlabel("epoch"); ax.legend()

    ax = axes[4,2]
    actual_ratio = weighted_norm / np.maximum(data_norm, 1e-12)
    ax.axhline(diagnoser.config.PDE_MAX_GRAD_RATIO, label="target ratio cap")
    ax.plot(epochs, data[:, LogCol.TARGET_GRAD_RATIO], label="target ratio")
    ax.plot(epochs, actual_ratio, label=f"actual weighted ratio ({actual_ratio[-1]:.3g})")
    ax.set_title("PDE gradient influence"); ax.set_xlabel("epoch"); ax.set_ylim(bottom=0); ax.legend()

    plotSamplingDistribution(sampling_axes, diagnoser.data)
    centers, residuals = residual_snapshot if residual_snapshot is not None else (None, None)
    plotResidualProjections(projection_axes, projection_colorbar, diagnoser, residuals,
                              centers, boundaries, detail_axes=detail_axes)
    
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def renderForcePlots(forces, dashboard_dir):
    if not forces.count:
        return
    start = max(0, forces.count - 2000)
    epochs = forces.epochs[start:forces.count].numpy()
    history = (forces.history[start:forces.count] / forces.force_scale[None, :, None, None]).numpy()
    components = ("Drag $C_D$ (+x)", "Lift $C_L$ (+z)", "Total $C_F$")
    for delta, filename in ((False, "force_monitor.png"), (True, "force_delta.png")):
        field = 2 if delta else 0
        values, intervals = history[:, :, field, :], history[:, :, field + 1, :]
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        for i, (ax, component) in enumerate(zip(axes, components)):
            series = [(values[:, case, i], intervals[:, case, i], label, False)
                      for case, label in enumerate(forces.case_labels)]
            if len(forces.case_labels) > 1:
                mean = values[:, :, i].mean(axis=1)
                interval = np.linalg.norm(intervals[:, :, i], axis=1) / len(forces.case_labels)
                series.append((mean, interval, "Equal-case mean", True))
            for y, error, label, mean in series:
                line, = ax.plot(epochs, y, label=label, linewidth=1.6 if mean else 1,
                                linestyle="--" if mean else "-", marker="." if len(epochs) < 20 else None,
                                color="0.2" if mean else None)
                lower = y - error
                if i == 2 and not delta:
                    lower = np.maximum(lower, 0)
                ax.fill_between(epochs, lower, y + error, color=line.get_color(), alpha=.13, linewidth=0)
            if delta:
                ax.axhline(0, color="0.55", linewidth=.8, zorder=0)
            ax.set_ylabel(f"{'Δ ' if delta else ''}{component}")
            ax.grid(alpha=.18)
        if delta and not np.isfinite(values).any():
            axes[1].text(.5, .65, "Waiting for consecutive optimizer updates", ha="center",
                         transform=axes[1].transAxes)
        axes[-1].set_xlabel("Optimizer epoch")
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        axes[-1].ticklabel_format(axis="x", style="plain", useOffset=False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .99), ncol=min(len(labels), 4),
                   frameon=False, title=f"{forces.samples_per_case} fixed wall draws per case · Approx. 95% sampling intervals"
                   if forces.samples_per_case > 1 else "One wall draw per case")
        fig.tight_layout(rect=(0, 0, 1, .89))
        path = dashboard_dir / filename
        temp = path.with_suffix(".tmp")
        fig.savefig(temp, format="png", dpi=120)
        plt.close(fig)
        temp.replace(path)


def plotResidualProjections(axes, colorbar_axis, diagnoser, residual, centers, boundaries, *, detail_axes=()):
    if centers is None or len(centers) == 0:
        for ax in axes:
            ax.set_axis_off()
        axes[1].text(.5, .5, "Residual locations unavailable", ha="center", va="center",
                     transform=axes[1].transAxes)
        colorbar_axis.set_axis_off()
        return

    positions = centers.detach().cpu().numpy()
    magnitude = np.linalg.norm(residual.detach().cpu().numpy().astype(np.float64), axis=1)
    bounds, wall = _projectionGeometry(diagnoser, positions, boundaries)
    center = bounds.mean(axis=0)
    if len(wall):
        wall_low, wall_high = wall.min(axis=0), wall.max(axis=0)
        center = np.where((wall_low <= center) & (center <= wall_high), center,
                          (wall_low + wall_high) / 2)

    cell_width = float((bounds[1] - bounds[0]).max()) / 400 or 1.0
    first = np.floor((bounds[0] - center) / cell_width + .5).astype(int)
    last = np.ceil((bounds[1] - center) / cell_width + .5).astype(int)
    edges = [mid + (np.arange(lo, hi + 1) - .5) * cell_width
             for mid, lo, hi in zip(center, first, last)]

    planes = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    means = []
    for i, j, _ in planes:
        coordinates = positions[:, i], positions[:, j]
        bins = edges[i], edges[j]
        counts = np.histogram2d(*coordinates, bins=bins)[0]
        total = np.histogram2d(*coordinates, bins=bins, weights=magnitude)[0]
        mean = np.divide(total, counts, out=np.full_like(total, np.nan), where=counts > 0)
        means.append(np.ma.masked_invalid(mean.T))

    max_mean = max((float(mean.max()) for mean in means if mean.count()), default=0.)
    norm = (SymLogNorm(linthresh=max_mean / 1000, vmin=0, vmax=max_mean) if max_mean > 0
            else Normalize(vmin=0, vmax=1))
    directions = "xyz"
    outline = wall[::max(1, (len(wall) + 2199) // 2200)]
    views = [(axes, bounds, "residual projection")]
    if len(detail_axes) and len(wall):
        span = wall_high - wall_low
        detail_bounds = np.stack((np.maximum(bounds[0], wall_low - span * [.2, 1.5, 1.5]),
                                  np.minimum(bounds[1], wall_high + span * [1.2, 1.5, 1.5])))
        views.append((detail_axes, detail_bounds, "rocket and wake detail"))
    for view_axes, limits, label in views:
        for ax, (i, j, k), mean in zip(view_axes, planes, means):
            ax.scatter(outline[:, i], outline[:, j], s=.5, color="0.25", alpha=.23, zorder=3)
            colors = ax.pcolormesh(edges[i], edges[j], mean, cmap="viridis", norm=norm, zorder=2)
            ax.axvline(center[i], color="0.45", linestyle="--", linewidth=.7)
            ax.axhline(center[j], color="0.45", linestyle="--", linewidth=.7)
            ax.set(xlim=limits[:, i], ylim=limits[:, j], xlabel=f"{directions[i]} (m)",
                   ylabel=f"{directions[j]} (m)",
                   title=f"{directions[i].upper()}{directions[j].upper()} {label}\n"
                         f"{directions[k]} = {center[k]:.3g} m")

    colorbar_axis.figure.colorbar(colors, cax=colorbar_axis, label=r"Mean PDE residual magnitude $\|r\|_2$")


def _projectionGeometry(diagnoser, positions, boundaries):
    geometry = getattr(diagnoser, "_residual_projection_geometry", None)
    if geometry is not None:
        return geometry

    data = getattr(diagnoser, "data", None)
    if data is None:
        return np.stack((positions.min(axis=0), positions.max(axis=0))), np.empty((0, 3))

    length, cross = diagnoser.model.coordinate_lengths
    lengths = np.array((length, cross, cross))
    inputs = data._all_inputs[:, :3]
    bounds = np.stack((inputs.amin(dim=0).cpu().numpy(), inputs.amax(dim=0).cpu().numpy())) * lengths
    walls = [faces[:, :3].cpu().numpy() for group, faces, _ in getattr(boundaries, "groups", ())
             if group == "wall"]
    wall = np.concatenate(walls) * lengths if walls else np.empty((0, 3))
    diagnoser._residual_projection_geometry = bounds, wall
    return bounds, wall


def plotSamplingDistribution(axes, dataset):
    if dataset is None:
        for ax in axes:
            ax.text(.5, .5, "Sampling distribution unavailable", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()
        return

    def numpy(tensor):
        return tensor.detach().cpu().numpy()

    reference = getattr(dataset, "_sampling_plot_reference", None)
    if reference is None:
        targets = numpy(dataset._all_targets)
        eligible = ~numpy(dataset._val_mask)
        crossflow = numpy(dataset._crossflow_sampling_scores)
        probabilities = numpy(dataset._sampling_probabilities)[eligible]
        pressure_low = targets[eligible, 3].min()
        pressure_span = targets[eligible, 3].max() - pressure_low
        pressure_span = pressure_span if pressure_span > 0 else 1.
        columns = [np.clip(1 - targets[:, 0], 0, 1), crossflow[:, 0], crossflow[:, 1],
                   (targets[:, 3] - pressure_low) / pressure_span]
        edges = [np.linspace(0, 1, 41), np.linspace(-1, 1, 41),
                 np.linspace(-1, 1, 41), np.linspace(0, 1, 41)]
        reference = {"edges": edges, "pressure_low": pressure_low, "pressure_span": pressure_span,
                     "population": [], "proposal": []}
        for values, bins in zip(columns, edges):
            population, _ = np.histogram(values[eligible], bins=bins)
            proposal, _ = np.histogram(values[eligible], bins=bins, weights=probabilities)
            reference["population"].append(100 * population / population.sum())
            reference["proposal"].append(100 * proposal / proposal.sum())
        dataset._sampling_plot_reference = reference

    targets = numpy(dataset.train_targets)
    crossflow = numpy(dataset.train_crossflow_scores)
    columns = [np.clip(1 - targets[:, 0], 0, 1), crossflow[:, 0], crossflow[:, 1],
               (targets[:, 3] - reference["pressure_low"]) / reference["pressure_span"]]
    names = ["u deficit", "v signed log", "w signed log", "pressure"]
    labels = ["1 - u/Uref", "Signed-log sampling score", "Signed-log sampling score",
              "p (scaled eligible range)"]
    for i, (ax, values, bins, name, label) in enumerate(zip(axes, columns, reference["edges"], names, labels)):
        selected, _ = np.histogram(values, bins=bins)
        selected = 100 * selected / max(selected.sum(), 1)
        ax.stairs(reference["population"][i], bins, color="0.6", linewidth=1,
                  label="Eligible CFD")
        ax.stairs(reference["proposal"][i], bins, color="tab:green", linestyle="--",
                  linewidth=1.2, label="Mixed draw weights")
        ax.stairs(selected, bins, color="tab:blue", linewidth=1.5, label="Selected training")
        ax.set_title(f"Sampling: {name}\n{len(targets):,} training points")
        ax.set_xlabel(label)
        ax.set_ylabel("Percent per display bin")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_yscale("linear")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        if i == 0:
            ax.legend(fontsize=8)
    
def saveParityPlots(fields, name, ax):
    pred, true = fields[name]

    pred_np = pred.detach().cpu().numpy().ravel()
    true_np = true.detach().cpu().numpy().ravel()

    ss_res = np.sum((true_np - pred_np) ** 2)
    ss_tot = np.sum((true_np - np.mean(true_np)) ** 2)

    if ss_tot > 1e-12:
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = np.nan

    max_points = 5000

    if len(true_np) > max_points:
        idx = np.random.choice(
            len(true_np),max_points,replace=False)
        true_plot = true_np[idx]
        pred_plot = pred_np[idx]
    else:
        true_plot = true_np
        pred_plot = pred_np

    ax.scatter(true_plot,pred_plot,s=2,alpha=0.4,rasterized=True,label=f"$R^2$ = {r2:.4f}")

    low = min(true_np.min(),pred_np.min())

    high = max(true_np.max(),pred_np.max())

    ax.plot([low, high],[low, high],"r--",linewidth=1.0)

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_xlabel("CFD truth")
    ax.set_ylabel("PINN prediction")
    ax.set_title(f"{name} parity")
    ax.grid(alpha=0.25)
    ax.legend()
