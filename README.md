# Aerodynamic PINN

A PyTorch physics-informed neural network for steady, three-dimensional aerodynamic flow. Training combines OpenFOAM velocity and pressure targets with boundary conditions and a finite-volume mean momentum balance.

## Changelog

- **v1.1**
  - Switched to Run E and Run D cell-center and wall-face exports. Restricted supervised training, validation, and collocation to a cylinder around the body and wake. Updated the case reference scales and started Adam at `1e-4`.
  - Added an STL-gated near-wall MLP that corrects the vector potential before the curl. It uses wall distance, normals, and body geometry. Reduced default Fourier bands to 1, 2, 4, and 8 and disabled the extra streamwise band by default.
  - Train on volume labels alone for 100,000 epochs. Then initialize the cell-centered OpenFOAM momentum stencil with frozen CFD fluxes and viscosity, enable separate normal and tangential no-slip penalties and centered wall-pressure supervision, and weight the momentum loss using smoothed gradient alignment.
  - Use 25,000 base training points plus up to 5,000 near-wall points. Rotate both draws every 10 epochs using regional error, with active counts bounded at 75–150% of the initial draw. Evaluate 50,000 fixed holdout cells every 50 epochs.
  - Substantially reduced training overhead by deferring physics work during the supervised phase, reusing prepared inputs for unchanged training points, moving chart rendering into the browser, and writing checkpoints in the background. On Apple Silicon, training selects the Metal GPU through PyTorch MPS when available, batches Adam's parameter updates, caches prepared stencil inputs, and prefetches momentum batches. CUDA and CPU remain available.
  - Checkpoints retain the supervised rotations and runtime history, and the first joint-training checkpoint is saved separately.
  - Replaced rendered plots with live browser charts for losses, validation, near-wall profiles, residuals, forces, and runtime. The desktop grid uses four charts per row, L2 axes start at zero, log axes limit isolated extremes, and browser disconnects are handled quietly.

- **v1.0.f** — Added joint finite-volume training from epoch zero, regional collocation, an optional streamwise Fourier band, and expanded force and residual diagnostics.
- **v1.0.e** - Removed signed wake vorticity supervision due to computational cost and conflicting cosine gradients with data supervision. Drastically worsened normal and tangentional boundary conditions at the nosecone. We'll get 'em next time.
- **v1.0.d** — Added signed wake vorticity supervision, held-out vorticity validation, and a dashboard breakdown of which losses drive training.
- **v1.0.c** — Reconstructed velocity from a vector potential to enforce continuity. Added mesh-based boundary warm-up and loss, plus exponential learning-rate decay.
- **v1.0.b** — Reserved 5% of the training batch for persistent near-body and wake points from both reference speeds.

## Setup

Install PyTorch for your device and install NumPy, pandas, and SciPy.
Training uses Apple MPS or NVIDIA CUDA when available and falls back to the CPU. PyTorch uses the available logical CPUs for parallel CPU operations. Training uses one device per run.

## Data

The default cases use the solved OpenFOAM fields for the ogive body at **33.274 m/s** (Run E, time 2000) and **82.601 m/s** (Run D, time 1000). Both use `newData/5-1-Ogive-Nosecone.stl`, scaled from inches to meters, for wall distance and regional sampling. Each case defines its reference lengths and density in `CASE_FILES`.

| Case directory | Supervised volume data | Wall-face data |
| --- | --- | --- |
| `newData/Run_E` | `fluid_cell_centers.csv` | `wall_face_fields.csv` |
| `newData/Run_D` | `fluid_cell_centers.csv` | `wall_face_fields.csv` |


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
| `cell_id` | OpenFOAM cell index |
| `wallDist` | Distance from the exported cell center to the body wall in meters |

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

The CSVs are loaded into memory together. The default split requests a 25,000-point base training draw and a fixed 50,000-point validation set. Up to 150,000 eligible cells remain reserved outside training to preserve the existing split.

Keep each case's ASCII OpenFOAM `constant/polyMesh/{points,faces,owner,neighbour,boundary}`, `constant/transportProperties`, and `0/U` next to its CSVs. Mesh lists can be plain or gzip-compressed. The volume table follows OpenFOAM cell-ID order and labels its rows `internalMesh` in `Block Name`. The wall CSV supplies `face_id`, `Block Name`, `Points_0` through `Points_2`, `p`, `area`, and `nut`.

Place `stencil-cells.raw`, `stencil-faces.raw`, `stencil-patches.raw`, and `stencil-wall.raw` under both `newData/Run_E/2000` and `newData/Run_D/1000`. The exports supply the mesh stencil, saved face fluxes, and frozen eddy viscosity. Provision the case files and any resume checkpoint locally.

## Run training

```bash
python -u main.py
```

Settings are edited directly in `config.py`; there are no command-line configuration arguments. Run from the repository root so dashboard files and checkpoints are written to the expected directories.

Training starts a dashboard server on port **8000** and attempts to open [http://localhost:8000/index.html](http://localhost:8000/index.html). Only one training process should use that port at a time. The server binds to all network interfaces.

## Model and training

Epochs 0–99,999 use volume supervision only. Collocation, physics losses, and force and residual diagnostics start at epoch 100,000. During the supervised phase, plots refresh every 500 epochs and dashboard status updates every 10. The default checkpoint directory is `checkpoints/ogive_supervised_100k`.

An eight-layer, width-128 tanh network receives Fourier-encoded spatial coordinates and a separate case speed. Optional streamwise-only bands are disabled by default. A gated near-wall MLP adds a correction to the vector potential before the curl.

The raw network outputs are vector potentials `[ax, ay, az]` and normalized pressure. With `X = x/l_ref`, `Y = y/cross_ref`, `Z = z/cross_ref`, and `beta = l_ref/cross_ref`, `model.forward()` reconstructs the normalized velocities:

```text
u = 1 + beta * (d(az)/dY - d(ay)/dZ)
v = beta * d(ax)/dZ - d(az)/dX
w = d(ay)/dX - beta * d(ax)/dY
```

This enforces `du/dX + beta * (dv/dY + dw/dZ) = 0` up to floating-point precision. Reference lengths must match across cases. Supervised targets and validation use `[u, v, w, p]`. Forward prediction evaluates the curl using the chain rule for the Fourier features and tanh layers, so inference works without building an autograd graph. Momentum training still differentiates through the curl.

At epoch 100,000, the objective adds the boundary losses and a weighted Smooth L1 loss on the three momentum residuals. Continuity remains a diagnostic because the curl construction enforces it. The supervised training subset refreshes throughout the run.

Validation evaluates the fixed holdout every 50 epochs in both training phases.

Training and validation use a cylinder along the x-axis from −1.0 m to 7.5 m with a radius of 0.75 m. Fourier coordinate bounds come from the full-domain reference draw, and target scales come from eligible training cells inside the cylinder.

The velocity boundary loss uses the body wall and penalizes all three velocity components. Wall faces are sampled by area within each case, with equal weight between cases.

The wall pressure loss uses the exported pressure from each case's wall-face CSV. It samples faces in proportion to area, converts pressure errors to pressure coefficient units, and subtracts the sampled mean error separately for each case. The loss is the mean squared centered error with equal weight between cases. Volume pressure supervision continues to set the pressure datum. Set `WALL_PRESSURE_WEIGHT = 0` to disable the term.

The momentum controller estimates a target weight from the supervised and momentum gradient norms and their smoothed cosine similarity. Each optimizer update moves the applied weight partway toward that target, with a limit on upward growth. When the initial flow gives a zero momentum gradient, the controller measures it again on the next update.

The supervised loss divides each field error by the standard deviation of eligible training cells inside the cylinder, with a minimum scale of `1e-6`. These scales stay fixed as training points rotate. The dashboard reports unscaled component MSE.

Supervised sampling mixes distributions over streamwise velocity deficit, signed-log crossflow scores, and pressure. Occupied ranges receive equal proposal mass within each field, and the field distributions are combined using `SUPERVISED_SAMPLING_FIELD_WEIGHTS`. Sampling scores do not transform the physical targets. Validation points are excluded from training selection.

The base supervised draw uses `N_TRAIN_POINTS` points and reserves 2.5% for persistent wake points by default. `N_NEAR_WALL_TRAIN_POINTS` controls how many additional near-wall points to draw. Both quotas are split across the loaded cases. Near-wall points have a positive exported `wallDist` of at most 0.10 m. Wake points are farther from the body, downstream of each case's `wake_start_x`, and have a streamwise velocity deficit above 5%. Only interior mesh rows are eligible when the export includes `Block Name`. If a case has too few eligible near-wall cells, the sampler appends the eligible cells. Unfilled wake slots go to the rotating base draw. Validation is selected first and excluded from both draws. Set either quota to zero to disable it.

The base and extra near-wall draws each rotate their oldest batch every 10 epochs. Both use 50 batches by default. Base replacements favor regions with higher global prediction error. Near-wall replacements favor regions with higher corrected velocity error and weight candidates by the wall gate. Each region stays between 75% and 150% of its initial active count in its draw. The draws use separate candidate pools outside the validation reserve, and checkpoints preserve compatible rotations.

Wake-vorticity supervision compares the signed streamwise curl of the predicted velocity with the exported `vorticity_0` field, scaled by `l_ref / u_ref`. It samples up to 64 wake points per case per step, preferring the persistent wake subset when available. A Smooth L1 loss uses each case's fixed training RMS vorticity scale. The dashboard reports relative L2 on a separate fixed subset of validation wake points. Set `VORTICITY_LOSS_WEIGHT = 0` to disable this term. CSVs without `wallDist` need both vorticity supervision and persistent sampling disabled.

PDE collocation draws equally from two fixed pools of interior cells, mixing uniform and residual-weighted sampling. The default stencil reconstructs gradients from predicted cell-centered fields. Saved CFD face fluxes set the advection direction and magnitude, and frozen effective viscosity sets the viscous terms. The continuity diagnostic sums the saved face fluxes over each cell. Set `CFD_STENCIL_DIR = None` to use the face-quadrature residual instead.

Each PDE cell must have all its vertices inside the training cylinder. The crop uses the original mesh cells and their faces.

`COLLOCATION_REGION_QUOTAS` sets per-case proportions for sampling without replacement. The default 480 cells per case are divided into 60 fin cells within 1 mm of the body, 144 fin cells from 1 mm to 10 cm, 44 other cells within 10 cm of the body, 24 wake-core cells, and 208 remaining cells. The fin region runs from `x = 3.0 m` to `wake_start_x`. The wake core is downstream of `wake_start_x`, outside the near-body shell, within 0.55 m of `y = -0.15 m` and 0.35 m of `z = 0`. Wall distance uses the body mesh triangles. A region with too few eligible cells yields its extra slots to unsampled cells in the same case. The counts scale with `N_COLLOCATION`. For the original sampler, set the quotas to `None` and use `N_COLLOCATION = 1024`.

Adam starts at `LR` and halves the learning rate every `LR_DECAY_HALF_LIFE` epochs, down to `LR_MIN`. Resuming retains Adam's optimizer state and sets the rate for the next epoch using the same schedule.

## Default configuration

| Setting | Default |
| --- | --- |
| `EPOCHS` | 500,000 |
| `LR` | `1e-4` |
| `LR_DECAY_HALF_LIFE` | 5,000 epochs |
| `LR_MIN` | `1e-5` |
| `TRAINING_CYLINDER` | `(-1.0, 7.5, 0.75)` in meters as `(x_min, x_max, radius)` |
| `N_TRAIN_POINTS` | 25,000 |
| `N_NEAR_WALL_TRAIN_POINTS` | Up to 5,000 additional points |
| `VALIDATION_EVERY` | 50 epochs |
| `VALIDATION_BATCHES` | 50 |
| `N_VAL_POINTS` | 50,000 |
| `N_COLLOCATION` | 960 cells per batch |
| `COLLOCATION_CELLS_PER_CASE` | 4,096 |
| `COLLOCATION_REGION_QUOTAS` | 60, 144, 44, 24, and 208 cells per case in the region order above |
| `STREAMWISE_FOURIER_FREQUENCIES` | `()` |
| `PDE_MAX_GRAD_RATIO` | 0.3 |
| `PDE_GRADIENT_EVERY` | 50 epochs |
| `PDE_WEIGHT_HALF_LIFE` | 25 optimizer updates |
| `PDE_LAMBDA_MAX_GROWTH_FACTOR` | 2 per gradient-measurement interval |
| `SUPERVISED_REFRESH_EVERY` | 10 epochs |
| `SUPERVISED_BATCHES` | 50 |
| `SUPERVISED_PERSISTENT_WAKE_FRACTION` | 0.025 of the base draw |
| `SUPERVISED_NEAR_BODY_DISTANCE` | 0.10 m |
| `SUPERVISED_WAKE_DEFICIT` | 0.05 |
| `VORTICITY_LOSS_WEIGHT` | 0.0 |
| `VORTICITY_POINTS_PER_CASE` | 64 |
| `LOSS_GRADIENT_DIAGNOSTIC_EVERY` | 250 epochs, or 0 to disable |
| `COLLOCATION_REFRESH_EVERY` | 200 epochs |
| `PRINT_EVERY` | 1 epoch between dashboard status writes |
| `PLOT_EVERY` | 50 epochs |
| `CHECKPOINT_SAVE_EVERY` | 100 epochs |
| `CHECKPOINT_DIR` | `checkpoints/ogive_supervised_100k` |
| `BOUNDARY_POINTS_PER_GROUP` | 256 |
| `BOUNDARY_LOSS_WEIGHT` | 1.0 |
| `WALL_PRESSURE_WEIGHT` | 1.0, or 0 to disable |
| `WALL_PRESSURE_SAMPLES_PER_CASE` | 256 area-weighted wall-face draws per update |
| `FORCE_SAMPLES_PER_CASE` | 256 fixed wall-face draws per case every 50 joint-training epochs, or 0 to disable |
| `AUTO_RESUME` | `True` |

`PDE_MAX_GRAD_RATIO` caps the target weighted momentum-to-data gradient ratio from the first update. With a fixed target, the applied weight closes half the remaining gap every `PDE_WEIGHT_HALF_LIFE` updates when the upward growth limit is inactive. The limit still bounds upward changes per update.

## Dashboard and checkpoints

The browser renders live loss histories, regional error maps, and physics diagnostics from JSON. Spatial snapshots update every 500 supervised epochs and every 50 joint-training epochs. History charts show up to 20,000 epochs. Relative L2 starts at zero, and log axes limit the influence of isolated extremes.

The total-loss breakdown shows weighted scalar contributions and periodically samples weighted parameter-gradient norms before Adam. Norm shares compare magnitudes; they do not account for cancellation between gradients. Mass continuity contributes zero to the objective because the curl enforces it. Its residual is still shown separately.

| Output | Purpose |
| --- | --- |
| `dashboard/status.json` | Latest metrics and training progress |
| `dashboard/alerts.json` | Runtime alert entries |
| `dashboard/live_charts.json` | Optimization, force, physics details, and runtime chart data |
| `dashboard/wall_charts.json` | Near-wall profile and surface chart data |
| `dashboard/diagnostic_charts.json` | Validation parity, bias, field-error maps, and momentum-residual maps |
| `checkpoints/ogive_supervised_100k/checkpoint_latest.pt` | Most recent saved training state |
| `checkpoints/ogive_supervised_100k/checkpoint_previous.pt` | Previous saved state |
| `checkpoints/ogive_supervised_100k/checkpoint_pde_start.pt` | First joint-training checkpoint in a new directory |

Force estimates integrate model pressure and deviatoric viscous traction on the body wall. The dashboard reports dimensionless drag `C_D` along `+x`, lift `C_L` along `+z`, and total force coefficient `C_F` from the magnitude of the integrated 3D vector. Each case is divided by `0.5 * rho_ref * u_ref**2 * a_ref` before computing the equal-case mean. The reference area `a_ref` in `CASE_FILES` is 0.0237645964 m² for both cases, matching OpenFOAM's `Aref`.

Wall viscosity uses the molecular value plus frozen wall `nut` from the matching OpenFOAM face ID. Each case reuses a fixed sample drawn proportional to face area. Shading is an approximate 95% interval for surface-sampling error, reported on the same coefficient scale. Changes use paired differences from the same faces at consecutive epochs. The recent plots show the last 2,000 updates, and checkpoints retain the dimensional history and the last paired sample.

With `AUTO_RESUME = True`, startup loads the latest checkpoint, falling back to the previous file if the latest is missing or cannot be deserialized. Checkpoints store model weights, optimizer state, loss-controller state, diagnostic histories, the supervised rotations, and the saved epoch. Training continues from the next epoch. Changing the cylinder starts new training and validation curves.

To start an independent run, preserve existing checkpoints in another directory and set `AUTO_RESUME = False`. Disabling resume alone does not change the output directory. Keep architecture and spatial-frequency settings compatible when resuming.

Vector-potential runs use a separate checkpoint directory to preserve earlier direct-velocity runs. Old direct-velocity checkpoints cannot be resumed with this output transformation. Loading checks the velocity representation, reference lengths, and spatial frequencies before applying weights. New streamwise bands can be appended on resume. Their input weights and Adam moments start at zero. Keep a copy of the original checkpoint to compare with the original encoding.

Non-finite predictions, newly calculated PDE residuals, total loss, or parameter gradients raise an error before the optimizer step. Interrupting training does not trigger an extra checkpoint save; restarting uses the most recent scheduled save.

CFD inputs, checkpoints, generated diagnostics, and local architecture and roadmap notes are excluded from normal staging by [the Git allowlist](.gitignore).

## Source layout

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Assemble the dataset, model, optimizer, diagnostics, and trainer |
| [config.py](config.py) | Case metadata, column mapping, and training settings |
| [data.py](data.py) | CSV loading, nondimensionalization, sampling, and validation split |
| [model.py](model.py) | Tanh network, spatial Fourier features, and scaled curl velocity outputs |
| [losses.py](losses.py) | Supervised loss, PDE residual, and PDE gradient controller |
| [boundaries.py](boundaries.py) | Cylinder mask, mesh boundary geometry, and velocity constraints |
| [colloc.py](colloc.py) | Residual-adaptive collocation near the body and in the wake |
| [training.py](training.py) | Training loop, validation schedule, and learning-rate updates |
| [validation.py](validation.py) | Fieldwise and regional validation errors |
| [diagnostics.py](diagnostics.py) | Training and validation history buffers |
| [checkpoint.py](checkpoint.py) | Save, rotate, validate, and restore checkpoints |
| [dashboard/](dashboard/) | Browser interface, JSON reporting, plots, and HTTP server |

## Current scope

The steady RANS mean momentum residual uses the exported `nut` and the case pressure convention. It approximates face fluxes from model predictions and gradients. The CFD solver uses its own face reconstruction and wall treatment, and solving the SST transport equations would require additional outputs and losses.

Collocation excludes cells that touch a boundary face, where patch-specific fluxes would be needed. The velocity boundary loss applies soft constraints. Validation points come from the same geometries and speeds as training.
