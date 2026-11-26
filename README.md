# Aerodynamic PINN

A PyTorch physics-informed neural network for steady, three-dimensional aerodynamic flow. Training combines OpenFOAM velocity and pressure targets with boundary conditions and a finite-volume mean momentum balance.

## Changelog

- **v1.0.f**
  - Joint training starts at epoch 0 with a finite-volume momentum loss and smoother updates to its weight.
  - Added regional PDE sampling and a streamwise Fourier band that can be enabled when resuming training.
  - Added finer residual maps and plots of drag, lift, and total force coefficients, including per-step changes and sampling uncertainty.
  - Standardized Python names to camel case and simplified error messages.
- **v1.0.e** - Removed signed wake vorticity supervision due to computational cost and unsatisfactory convergence performance.
- **v1.0.d** — Added signed wake vorticity supervision, held-out vorticity validation, and a dashboard breakdown of which losses drive training.
- **v1.0.c** — Reconstructed velocity from a vector potential to enforce continuity. Added mesh-based boundary warm-up and loss, plus exponential learning-rate decay.
- **v1.0.b** — Reserved 5% of the training batch for persistent near-body and wake points from both reference speeds.

## Setup
Training automatically uses CUDA when available and otherwise uses the CPU. Apple Metal/MPS is not selected by the current entry point. Current model uses user-edited OpenFoam files to properly train (deleting a few columns for concision).

`paraviewWallDist.txt` is a separate ParaView Programmable Filter script for checking wall distances and boundary conditions. It is not utilized yet as it is part of a future expansion to fully close the turbulence model in this model

## Data

The default cases use reference velocities of **33.27 m/s** and **82.6 m/s**. Each case also defines its longitudinal length, cross-stream length, and reference density in `CASE_FILES`.

The required CSV columns are mapped as follows:

| CSV column | Field |
| --- | --- |
| `Points_0` | `x` |
| `Points_1` | `y` |
| `Points_2` | `z` |
| `U_0` | `u` |
| `U_1` | `v` |
| `U_2` | `w` |
| `p` | Pressure |
| `nut` | Kinematic eddy viscosity |

The loader adds the reference velocity from `CASE_FILES`; it does not require a `u_ref` column in the CSV. Additional export columns can remain in the files. Update `COLUMN_MAP` if the export uses different names.

Data is physically nondimensionalized before training:

| Quantity | Scaling |
| --- | --- |
| Longitudinal coordinate | `x / l_ref` |
| Cross-stream coordinates | `y / cross_ref`, `z / cross_ref` |
| Case-conditioning input | `Uref / max(Uref across cases)` |
| Velocity targets | `u / Uref`, `v / Uref`, `w / Uref` |
| Pressure target | `p / Uref²` |

The CSV pressure is in pascals. The momentum residual divides it by the case density, while pressure supervision keeps the existing `p / Uref²` scaling.

The CSVs are loaded into memory together. The default split requests 50,000 training points and 50,000 validation points from the combined population, so provide enough eligible rows or reduce those settings.

`Data/` is excluded from Git. Supply the CSV files with the `internalMesh` point export and keep each case's ASCII OpenFOAM `constant/polyMesh/{points,faces,owner,neighbour}` and `constant/transportProperties` next to its CSV. Velocity boundary training also uses `constant/polyMesh/boundary` and `0/U`. Mesh lists can be plain or gzip-compressed. Matching reordered CSV mesh points requires SciPy.

## Run training

```bash
python -u main.py
```

Settings are edited directly in `config.py`; there are no command-line configuration arguments. Run from the repository root so dashboard files and checkpoints are written to the expected directories.

Training starts a dashboard server on port **8000** and attempts to open [http://localhost:8000/index.html](http://localhost:8000/index.html). Only one training process should use that port at a time. The server binds to all network interfaces.

## Model and training

The network maps four nondimensional inputs, `[x, y, z, u_ref]`, to four nondimensional outputs, `[u, v, w, p]`. Inputs are mapped internally to `[-1, 1]`. Spatial Fourier features augment the three coordinate inputs before an eight-layer, width-128 tanh network. `STREAMWISE_FOURIER_FREQUENCIES` adds sine and cosine features for `x` alone, with an empty tuple for the original encoding. The default `128` band is about 0.234 m per cycle over the 30 m training span. The case-conditioning input remains separate from the Fourier features.

The raw network outputs are vector potentials `[ax, ay, az]` and normalized pressure. With `X = x/l_ref`, `Y = y/cross_ref`, `Z = z/cross_ref`, and `beta = l_ref/cross_ref`, `model.forward()` reconstructs the normalized velocities:

```text
u = 1 + beta * (d(az)/dY - d(ay)/dZ)
v = beta * d(ax)/dZ - d(az)/dX
w = d(ay)/dX - beta * d(ax)/dY
```

This enforces `du/dX + beta * (dv/dY + dw/dZ) = 0` up to floating-point precision. Reference lengths must match across cases. Supervised targets and validation use `[u, v, w, p]`. Forward prediction evaluates the curl using the chain rule for the Fourier features and tanh layers, so inference works without building an autograd graph. Momentum training still differentiates through the curl.

From epoch 0, the objective includes the CFD data loss, the boundary loss, and a Smooth L1 loss on the three momentum residuals. Continuity remains a diagnostic because the curl construction enforces it. The supervised training subset refreshes throughout the run, and validation remains fixed.

Slip patches penalize only normal velocity. Stationary no-slip walls penalize all three components, and fixed-value patches use the specified velocity divided by the reference speed. Faces are sampled by area within each case and condition group, and the groups receive equal weight. The mixed inlet/outlet patch is excluded from this prescribed-velocity loss.

The momentum controller estimates a target weight from the supervised and momentum gradient norms and their smoothed cosine similarity. Each optimizer update moves the applied weight partway toward that target, with a limit on upward growth. When the initial flow gives a zero momentum gradient, the controller measures it again on the next update.

Supervised errors are divided by the initial training-target standard deviation of each field, clamped to at least `1e-6`, before MSE is calculated. These four scales are printed at startup and retained across training-subset refreshes. Stored targets and model outputs retain their physical nondimensional scaling. Dashboard field losses report unscaled MSE; the optimizer uses the scaled errors.

Supervised sampling mixes distributions over streamwise velocity deficit, signed-log crossflow scores, and pressure. Occupied ranges receive equal proposal mass within each field, and the field distributions are combined using `SUPERVISED_SAMPLING_FIELD_WEIGHTS`. Sampling scores do not transform the physical targets. Validation points are excluded from training selection.

By default, 5% of the existing training budget is reserved for persistent near-body and wake points. The quota is split equally between those regions and across the loaded cases. Near-body points have a positive exported `wallDist` of at most 0.10 m. Wake points are farther from the body, downstream of each case's `wake_start_x`, and have a streamwise velocity deficit above 5%. Only interior mesh rows are eligible when the export includes `Block Name`. If a group falls short, its unused slots stay in the rotating sample. Validation is selected first and remains unchanged. Model input bounds and target scales use the original weighted draw. Set `SUPERVISED_PERSISTENT_FRACTION = 0` to disable the reservation or use CSVs without `wallDist`.

Wake-vorticity supervision compares the signed streamwise curl of the predicted velocity with the exported `vorticity_0` field, scaled by `l_ref / u_ref`. It samples up to 64 wake points per case per step, preferring the persistent wake subset when available. A Smooth L1 loss uses each case's fixed training RMS vorticity scale. The dashboard reports relative L2 on a separate fixed subset of validation wake points. Set `VORTICITY_LOSS_WEIGHT = 0` to disable this term. CSVs without `wallDist` need both vorticity supervision and persistent sampling disabled.

PDE collocation draws equal-sized batches from the two cases at their actual reference speeds. It mixes uniform and residual-weighted samples from fixed pools of interior CFD cells. Each residual sums advective, pressure, and deviatoric stress fluxes across the cell faces. The stress uses the case molecular viscosity and a fixed face viscosity reconstructed from the exported `nut`. The continuity diagnostic reports net mass flux with face-centroid quadrature.

`COLLOCATION_REGION_QUOTAS` sets per-case proportions for sampling without replacement. The default 480 cells per case are divided into 60 fin cells within 1 mm of the body, 144 fin cells from 1 mm to 10 cm, 44 other cells within 10 cm of the body, 24 wake-core cells, and 208 remaining cells. The fin region runs from `x = 3.0 m` to `wake_start_x`. The wake core is downstream of `wake_start_x`, outside the near-body shell, within 0.55 m of `y = -0.15 m` and 0.35 m of `z = 0`. Wall distance uses the body mesh triangles. A region with too few eligible cells yields its extra slots to unsampled cells in the same case. The counts scale with `N_COLLOCATION`. For the original sampler, set the quotas to `None` and use `N_COLLOCATION = 1024`.

Adam starts at `LR` and halves the learning rate every `LR_DECAY_HALF_LIFE` epochs, down to `LR_MIN`. Resuming retains Adam's optimizer state and sets the rate for the next epoch using the same schedule.

## Default configuration

| Setting | Default |
| --- | --- |
| `EPOCHS` | 500,000 |
| `LR` | `5e-5` |
| `LR_DECAY_HALF_LIFE` | 5,000 epochs |
| `LR_MIN` | `1e-5` |
| `N_TRAIN_POINTS` | 50,000 |
| `N_VAL_POINTS` | 50,000 |
| `N_COLLOCATION` | 960 cells per batch |
| `COLLOCATION_CELLS_PER_CASE` | 4,096 |
| `COLLOCATION_REGION_QUOTAS` | 60, 144, 44, 24, and 208 cells per case in the region order above |
| `STREAMWISE_FOURIER_FREQUENCIES` | `(128.0,)` |
| `PDE_MAX_GRAD_RATIO` | 0.3 |
| `PDE_GRADIENT_EVERY` | 50 epochs |
| `PDE_WEIGHT_HALF_LIFE` | 25 optimizer updates |
| `PDE_LAMBDA_MAX_GROWTH_FACTOR` | 2 per gradient-measurement interval |
| `SUPERVISED_REFRESH_EVERY` | 250 epochs |
| `SUPERVISED_PERSISTENT_FRACTION` | 0.05 |
| `SUPERVISED_NEAR_BODY_DISTANCE` | 0.10 m |
| `SUPERVISED_WAKE_DEFICIT` | 0.05 |
| `VORTICITY_LOSS_WEIGHT` | 0.0 |
| `VORTICITY_POINTS_PER_CASE` | 64 |
| `LOSS_GRADIENT_DIAGNOSTIC_EVERY` | 250 epochs, or 0 to disable |
| `COLLOCATION_REFRESH_EVERY` | 200 epochs |
| `VALIDATION_EVERY` | 20 epochs |
| `PRINT_EVERY` | 1 epoch between dashboard status writes |
| `PLOT_EVERY` | 100 epochs |
| `CHECKPOINT_SAVE_EVERY` | 100 epochs |
| `CHECKPOINT_DIR` | `checkpoints/vector_potential_boundaries` |
| `BOUNDARY_POINTS_PER_GROUP` | 256 |
| `BOUNDARY_LOSS_WEIGHT` | 1.0 |
| `FORCE_SAMPLES_PER_CASE` | 256 fixed wall-face draws per case per optimizer update, or 0 to disable |
| `AUTO_RESUME` | `True` |

`PDE_MAX_GRAD_RATIO` caps the target weighted momentum-to-data gradient ratio from the first update. With a fixed target, the applied weight closes half the remaining gap every `PDE_WEIGHT_HALF_LIFE` updates when the upward growth limit is inactive. The limit still bounds upward changes per update.

## Dashboard and checkpoints

The dashboard reads generated JSON and a combined training plot. It displays losses, fieldwise validation relative L2 errors, prediction statistics, parity plots, wake/freestream errors, PDE residual distributions, gradient diagnostics, and supervised sampling distributions.

The total-loss breakdown shows weighted scalar contributions and periodically samples weighted parameter-gradient norms before Adam. Norm shares compare magnitudes; they do not account for cancellation between gradients. Mass continuity contributes zero to the objective because the curl enforces it. Its residual is still shown separately.

| Output | Purpose |
| --- | --- |
| `dashboard/status.json` | Latest metrics and training progress |
| `dashboard/alerts.json` | Runtime alert entries |
| `dashboard/training_monitor.png` | Combined diagnostic plots |
| `dashboard/force_monitor.png` | Force coefficients by case and their equal-case mean |
| `dashboard/force_delta.png` | Signed force coefficient changes between successive optimizer updates |
| `checkpoints/vector_potential_boundaries/checkpoint_latest.pt` | Most recent saved training state |
| `checkpoints/vector_potential_boundaries/checkpoint_previous.pt` | Previous saved state |
| `checkpoints/vector_potential_boundaries/checkpoint_pde_start.pt` | First joint-training checkpoint in a new directory |

Force estimates integrate model pressure and deviatoric viscous traction on the body wall. The dashboard reports dimensionless drag `C_D` along `+x`, lift `C_L` along `+z`, and total force coefficient `C_F` from the magnitude of the integrated 3D vector. Each case is divided by `0.5 * rho_ref * u_ref**2 * a_ref` before computing the equal-case mean. The reference area `a_ref` in `CASE_FILES` is 0.0237645964 m² for both cases, matching OpenFOAM's `Aref`.

Wall viscosity uses the molecular value plus frozen wall `nut` reconstructed from the patch point export. Unmatched faces use molecular viscosity. Each case reuses a fixed sample drawn proportional to face area. Shading is an approximate 95% interval for surface-sampling error, reported on the same coefficient scale. Changes use paired differences from the same faces at consecutive epochs. The plots show the last 2,000 updates, and checkpoints retain the dimensional history and the last paired sample.

With `AUTO_RESUME = True`, startup loads the latest checkpoint, falling back to the previous file if the latest is missing or cannot be deserialized. Checkpoints store model weights, optimizer state, loss-controller state, diagnostic histories, and the saved epoch. Training continues from the next epoch.

To start an independent run, preserve existing checkpoints in another directory and set `AUTO_RESUME = False`. Disabling resume alone does not change the output directory. Keep architecture and spatial-frequency settings compatible when resuming.

Vector-potential runs use a separate checkpoint directory to preserve earlier direct-velocity runs. Old direct-velocity checkpoints cannot be resumed with this output transformation. Loading checks the velocity representation, reference lengths, and spatial frequencies before applying weights. New streamwise bands can be appended on resume. Their input weights and Adam moments start at zero. Keep a copy of the original checkpoint to compare with the original encoding.

Non-finite predictions, newly calculated PDE residuals, total loss, or parameter gradients raise an error before the optimizer step. Interrupting training does not trigger an extra checkpoint save; restarting uses the most recent scheduled save.

Datasets, checkpoints, generated diagnostics, dashboard JSON/images, logs, and Python caches are excluded by [.gitignore](.gitignore).

## Source layout

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Assemble the dataset, model, optimizer, diagnostics, and trainer |
| [config.py](config.py) | Case metadata, column mapping, and training settings |
| [data.py](data.py) | CSV loading, nondimensionalization, sampling, and validation split |
| [model.py](model.py) | Tanh network, spatial Fourier features, and scaled curl velocity outputs |
| [losses.py](losses.py) | Supervised loss, PDE residual, and PDE gradient controller |
| [boundaries.py](boundaries.py) | Read mesh boundary faces and apply velocity constraints |
| [colloc.py](colloc.py) | Residual-adaptive collocation sampling |
| [training.py](training.py) | Training loop, validation schedule, and learning-rate updates |
| [validation.py](validation.py) | Fieldwise and regional validation errors |
| [diagnostics.py](diagnostics.py) | Training and validation history buffers |
| [checkpoint.py](checkpoint.py) | Save, rotate, validate, and restore checkpoints |
| [dashboard/](dashboard/) | Browser interface, JSON reporting, plots, and HTTP server |
| [paraviewWallDist.txt](paraviewWallDist.txt) | Separate ParaView wall-distance utility |

## Current scope

The steady RANS mean momentum residual uses the exported `nut` and the case pressure convention. It approximates face fluxes from point exports and model gradients. The CFD solver uses its own cell-centered face reconstruction and wall treatment, and solving the SST transport equations would require additional outputs and losses.

Collocation excludes cells that touch a boundary face, where patch-specific fluxes would be needed. The velocity boundary loss applies soft constraints. Fixed validation points come from the same geometries and speeds as training.
