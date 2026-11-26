# Near-body and outer-flow PINNs

## Goal

Train two coupled vector-potential models for the same steady flow. One covers the body and its downstream wake. The other covers the outer flow. Use the existing frozen-SST mean momentum equation in both regions and train jointly from epoch 0. The experiment asks whether specialization improves wake crossflow and momentum balance at comparable training cost.

Keep the public prediction format `[u, v, w, p]`, the current CFD cases, and the existing single-model run as a baseline. The first implementation keeps the current treatment of physical boundaries. Velocity boundary conditions enter through the existing loss, and cells touching physical boundary faces stay outside the momentum loss.

## 1. Partition the CFD mesh

1. Reuse the OpenFOAM mesh readers in `boundaries.py` and `colloc.py`. Read points, faces, owners, neighbors, and physical patch names for each case. Assign regions before sampling momentum cells so both sides of every internal face have known region labels.
2. Define the near region as a shell around the body joined to a downstream envelope that follows the wake through the outlet. Use body patch geometry and fixed spatial extents in physical coordinates so routing can operate without CFD labels at inference. Choose extents from the training cases and freeze them before validation. Inspect streamwise slices to confirm that the near region is connected and that the interface stays outside the main wake shear layers.
3. Assign one region per cell. An internal face is an interface face when its owner and neighbor belong to different regions. Store its case ID, global face ID, cell IDs, centroid, oriented area vector, and reconstructed `nut`. Use the OpenFOAM owner-to-neighbor orientation. Exclude any momentum cell whose full set of face viscosities is unavailable.
4. Build regional interior-cell pools and a separate interface-face pool for each case. Reserve cells on both sides of the interface for paired sampling. Give the near region a fixed share of the training budget so wake coverage persists when residual-weighted probabilities refresh.
5. Route supervised points, inference queries, and physical boundary faces with the same mesh partition. Use the containing cell for point queries and a deterministic tie rule on interface faces. Keep the existing validation split. Define fixed near-body, wake, outer-flow, and interface validation subsets before comparing runs.

## 2. Couple the models through face flux

1. Wrap two existing `PINN` instances behind the same `forward(inputs)` interface. Each model predicts `[ax, ay, az, p]` internally and uses the existing scaled curl for velocity. Start with the current architecture, coordinate scales, Fourier frequencies, and pressure target normalization in both branches. Route ordinary queries through one branch and evaluate both branches on interface faces.
2. Use a common pressure datum for both predictions within each case. The current residual subtracts a batch reference pressure, so the coupled residual must share that reference across the branches. Keep CFD pressure supervision on both sides. The vector potentials have gauge freedom, so couple them through the observable velocities and fluxes.
3. Factor the current face evaluation into a shared operation. At each interface face, evaluate both models at the same location, with the same density, molecular viscosity, frozen face `nut`, and unit normal `n`. The mass flux per area is `rho * (U · n)`. The momentum flux per area is `rho * U * (U · n) + p * n - tau * n`, where `tau` is the current effective-viscosity deviatoric stress.
4. Start with the arithmetic average of the two oriented predictions as the shared numerical flux. Compute it once per face and multiply by face area once. Use the result with opposite signs in the owner and neighbor cell balances, then divide each balance by its own cell volume. Use the shared mass flux in the continuity diagnostic as well. This gives exact cancellation of the interface contribution in the discrete assembly.
5. Add an area-weighted interface loss on the jump in all three velocity components and all three normal momentum flux components. Compare the two original predictions with the same normal. Scale velocity jumps by `Uref` and momentum flux jumps by `rho * Uref²`. The interface loss reduces the physical jump between models. Log the jumps separately from the shared flux, since cancellation in the assembly alone gives no measure of agreement between the two predictions.

## 3. Integrate training from epoch 0

| File | Planned changes |
| --- | --- |
| `config.py` and `main.py` | Add an opt-in two-region mode. Configure the partition and sampling budgets. Use a separate checkpoint directory for the experiment. |
| `model.py` | Compose the two PINNs and provide routed predictions plus dual evaluation on interface faces. |
| `colloc.py` and `boundaries.py` | Reuse the mesh readers, retain global face IDs and region labels, and route physical boundary faces. |
| `data.py` | Assign regional labels, preserve the held-out split and persistent points, and give each region a fixed quota in the rotating supervised samples. |
| `losses.py` and `training.py` | Reuse the supervised loss and momentum equation in both regions. Assemble the shared interface flux and take a joint optimizer step with both regional objectives, the boundary loss, and the interface penalty. |
| `validation.py`, `diagnostics.py`, and `dashboard/` | Keep global metrics and add wake crossflow error by case, regional momentum components, interface jumps, and both controllers' gradient measurements. |
| `checkpoint.py` | Save both branches, optimizer state, both controllers' target and applied weights, partition settings, and mesh identity. Check partition and mesh compatibility when resuming. |

Give each region its own instance of the existing momentum-weight controller. Compute its cosine from the regional supervised and momentum losses on that branch's parameters. Keep the current weighting formula, sampling cadence, and per-update weight smoothing. The shared flux depends on both models, so retain gradients to both branches during the joint backward pass. Log interface and physical boundary gradient norms separately.

Apply all losses from epoch 0. Use a fixed total supervised and momentum-cell budget for the initial comparison. Count interface evaluations in measured runtime and memory. Start with fixed weights on the dimensionless interface terms and use measured jump and gradient statistics to decide whether those weights need adjustment. Keep the existing learning-rate schedule.

## 4. Verify and compare

1. Verify region coverage and routing in both cases. Every selected cell should belong to one region, and every selected interface face should have one cell from each region. Reversing the face orientation and exchanging owner and neighbor should leave the assembled balances invariant.
2. Copy identical single-model weights into both branches. Verify that the interface velocity and flux jumps are zero to numerical precision and that the two-region path reproduces the original field and cell residual on the same geometry. Confirm shared-face cancellation before dividing by cell volumes. Run a short joint update to verify finite gradients in both branches and confirm that checkpoint reload restores both controller states.
3. Compare the current single model, a single model with the same regional sampling quotas, and the two-region model with those quotas. Use the same data split and compare at matched wall-clock time. Start each configuration from the same compatible checkpoint or from matched initialization. Repeat across at least two seeds. Record parameter counts, peak memory, update count, and training time. If the split wins, compare it with a capacity-matched single model to isolate the value of the partition.
4. Measure held-out wake relative L2 for `v` and `w` by case, regional momentum RMS on fixed cells, and global velocity and pressure errors. Record area-weighted RMS and high percentiles of interface velocity and flux jumps. Inspect cross-stream cuts across the seam. If reference loads are available, compare integrated forces under the same pressure and wall-shear conventions. Treat regional raw and EMA cosine as diagnostics alongside the actual weighted gradient ratios.
5. Set allowable global-error and interface-jump tolerances before comparing runs. Keep the split if it gives repeatable gains in wake crossflow and near-region momentum without a significant seam or degradation of the global field. If regional sampling gives the same gain, keep the single model with regional sampling. If the split improves wake error but leaves a seam, inspect interface placement and the pressure datum before increasing the coupling weight.

## Follow-up for pointwise continuity

Shared face flux gives exact cancellation in the finite-volume assembly. Pointwise agreement depends on the interface penalty. If the seam remains physically significant, assess a smooth overlap that combines the vector potentials before taking the curl. This produces a divergence-free blended velocity. It also introduces a term involving the blending gradient and the difference between vector potentials, so that follow-up needs gauge alignment and an overlap-width study.

[Conservative PINNs with interface flux matching](https://doi.org/10.1016/j.cma.2020.113028)
