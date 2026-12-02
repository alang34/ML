import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
import numpy as np
from config import params
from boundaries import WallFaceViscosity, insideCylinder
from colloc import CellViscosity
from validation import RollingValidation
import random

class OpenFOAMDataSet(Dataset):
    def __init__(self, csv_files, input_cols, target_cols, n_train, n_val, power=-2, seed=params.SEED, min_weight=0,
                 *, persistent_wake_fraction=0.0, near_wall_count=0,
                 near_body_distance=0.10, wake_deficit=0.05,
                 supervise_vorticity=False, load_eddy_viscosity=False, load_wall_viscosity=False,
                 training_cylinder=None, wall_momentum_sampling=False, validation_batches=1):
        if not 0 <= persistent_wake_fraction < 1:
            raise ValueError("Persistent wake fraction must be in [0, 1)")
        if not isinstance(near_wall_count, int) or near_wall_count < 0:
            raise ValueError("Near-wall training count must be a nonnegative integer")
        if validation_batches < 1 or (validation_batches > 1 and validation_batches > n_val):
            raise ValueError("Rolling validation requires at least one point per batch")
        self.u_ref_scale = max(float(case["u_ref"]) for case in params.CASE_FILES)
        self.training_cylinder = training_cylinder
        data_list = []
        case_crops = []
        region_masks = []
        self.eddy_viscosity = {}
        self.wall_eddy_viscosity = {}
        columns = {*input_cols, *target_cols, "x", "y", "z", "u", "v", "w", "p",
                   "cell_id", "Block Name", "nut", "wallDist", "vorticity_0"}
        for csv in csv_files:
            csv = Path(csv)
            for case in params.CASE_FILES:
                if csv.resolve() == Path(case["path"]).resolve():
                    print(f"Match found! Adding u_ref to: {csv.name}")
                    if "wall_path" in case:
                        df = pd.read_csv(csv, usecols=lambda name: params.COLUMN_MAP.get(name, name) in columns)
                    else:
                        df = pd.read_csv(csv)
                    df = df.rename(columns=params.COLUMN_MAP)
                    if training_cylinder is not None:
                        in_case_crop = insideCylinder(df[["x", "y", "z"]].to_numpy(), training_cylinder)
                        case_crops.append(torch.from_numpy(in_case_crop))
                    if load_eddy_viscosity:
                        interior = df.loc[df["Block Name"].eq("internalMesh"), ["x", "y", "z", "nut"]]
                        closure = interior.to_numpy(copy=True)
                        if not len(closure) or not np.isfinite(closure).all() or (closure[:, 3] < 0).any():
                            raise ValueError(f"{csv.name} requires finite, nonnegative internalMesh nut values")
                        if "cell_id" in df:
                            ids = df["cell_id"].to_numpy()
                            if len(closure) != len(df) or not np.array_equal(ids, np.arange(len(df))):
                                raise ValueError(f"{csv.name} must contain one row per OpenFOAM cell in cell-ID order")
                            closure = CellViscosity(closure[:, :3], closure[:, 3])
                        self.eddy_viscosity[case["case_id"]] = closure
                    if load_wall_viscosity:
                        if "wall_path" in case:
                            wall = pd.read_csv(case["wall_path"], usecols=["face_id", "Block Name", "nut"])
                            if not np.isfinite(wall["nut"]).all() or (wall["nut"] < 0).any():
                                raise ValueError(f"{case['wall_path']} requires finite, nonnegative wall nut")
                            self.wall_eddy_viscosity[case["case_id"]] = {
                                name: WallFaceViscosity(patch["face_id"].to_numpy(), patch["nut"].to_numpy())
                                for name, patch in wall.sort_values("face_id").groupby("Block Name", sort=False)
                            }
                        elif {"Block Name", "nut"}.issubset(df):
                            wall = df.loc[~df["Block Name"].eq("internalMesh"), ["Block Name", "x", "y", "z", "nut"]]
                            self.wall_eddy_viscosity[case["case_id"]] = {
                                name: patch[["x", "y", "z", "nut"]].to_numpy(copy=True)
                                for name, patch in wall.groupby("Block Name", sort=False)
                            }
                    if (persistent_wake_fraction or near_wall_count or supervise_vorticity
                            or wall_momentum_sampling or validation_batches > 1):
                        if "wallDist" not in df or "wake_start_x" not in case:
                            raise ValueError(f"{csv.name} requires wallDist and wake_start_x for region sampling")
                        distance = df["wallDist"]
                        near_body = (distance > 0) & (distance <= near_body_distance)
                        wake = (distance > near_body_distance) & (df["x"] >= case["wake_start_x"])
                        wake &= df["u"] < (1 - wake_deficit) * case["u_ref"]
                        if "Block Name" in df:
                            interior = df["Block Name"].eq("internalMesh")
                            near_body &= interior
                            wake &= interior
                        near, downstream = near_body.to_numpy(), wake.to_numpy()
                        if training_cylinder is not None:
                            near, downstream = near[in_case_crop], downstream[in_case_crop]
                        region_masks.append((case["case_id"], near, downstream))
                    if supervise_vorticity:
                        if "vorticity_0" not in df:
                            raise ValueError(f"{csv.name} requires vorticity_0 for wake supervision")
                        df["vorticity_0"] *= case["l_ref"] / case["u_ref"]
                    df["u_ref"] = case["u_ref"]
                    df["u_ref"] = df["u_ref"] / self.u_ref_scale

                    df["x"] = df["x"] / case["l_ref"]
                    df["y"] = df["y"] / case["cross_ref"]
                    df["z"] = df["z"] / case["cross_ref"]
                    df["p"] = df["p"] / (float(case["u_ref"]) ** 2)

                    df["u"] = df["u"] / case["u_ref"]
                    df["v"] = df["v"] / case["u_ref"]
                    df["w"] = df["w"] / case["u_ref"]
                    data_list.append(df)
                    break
        if data_list:
            data_df = pd.concat(data_list, ignore_index=True)

            print("\n--- Success! ---")
            print("Final combined DataFrame shape:", data_df.shape)
            print("Columns:", data_df.columns.tolist())
        else:
            raise RuntimeError("No matching files were found.")
        self.input_cols = input_cols
        self.target_cols = target_cols
        missing_inputs = [col for col in input_cols if col not in data_df.columns]
        missing_targets = [col for col in target_cols if col not in data_df.columns]
        if missing_inputs:
            raise ValueError(f"Missing input columns: {missing_inputs}")
        if missing_targets:
            raise ValueError(f"Missing target columns: {missing_targets}")
        inputs = torch.tensor(data_df[input_cols].to_numpy(), dtype=torch.float32)

        targets = torch.tensor(data_df[target_cols].to_numpy(), dtype=torch.float32)

        print("Input columns:", input_cols)
        print("Target columns:", target_cols)
        print("Input tensor shape:", inputs.shape)
        print("Target tensor shape:", targets.shape)

        train_idx, val_idx = self.validationGen(inputs, targets, n_train, n_val, power=power, seed=seed, min_weight=min_weight)
        self._wall_distance = (torch.tensor(data_df["wallDist"].to_numpy(), dtype=torch.float32)
                               if "wallDist" in data_df else None)
        reference_inputs, reference_targets = inputs[train_idx], targets[train_idx]
        self.training_bounds = reference_inputs.amin(dim=0), reference_inputs.amax(dim=0)
        self.target_mean = reference_targets.mean(dim=0)
        vorticity = torch.as_tensor(data_df["vorticity_0"].to_numpy(), dtype=torch.float32) if supervise_vorticity else None
        if case_crops:
            keep = torch.cat(case_crops)
            new_indices = keep.cumsum(0) - 1
            val_keep = keep[val_idx]
            val_idx = new_indices[val_idx[val_keep]]
            if self._wall_distance is not None:
                self._wall_distance = self._wall_distance[keep]
            if n_val and not len(val_idx) and validation_batches == 1:
                raise ValueError("No held-out points inside the training cylinder")
            inputs, targets = inputs[keep], targets[keep]
            if vorticity is not None:
                vorticity = vorticity[keep]
            print(f"Training cylinder: {len(inputs):,} eligible points, {len(val_idx):,} held-out points")
        self._all_inputs, self._all_targets = inputs, targets
        self._crossflow_sampling_scores = self.getCrossflowSamplingScores(targets)
        self._val_mask = torch.zeros(len(targets), dtype=torch.bool)
        self._val_mask[val_idx] = True
        self.rolling_training = ()
        if validation_batches > 1:
            pool_count = min(3 * n_val, len(targets) - n_train - near_wall_count)
            if pool_count < 2 * n_val:
                raise ValueError("The validation reserve needs room for two full validation sets outside training")
            candidates = torch.where(~self._val_mask)[0]
            generator = torch.Generator().manual_seed(seed)
            order = torch.randperm(len(candidates), generator=generator)
            pool = torch.cat((val_idx, candidates[order[:pool_count - len(val_idx)]]))
            self._val_mask[pool] = True
            val_idx = pool[:n_val]
            print(f"Fixed validation: {len(val_idx):,} evaluated, {len(pool):,} reserved from training")
        self._sampling_probabilities = self.samplingProbabilities(
            targets, power, min_weight, self._val_mask,
            crossflow_scores=self._crossflow_sampling_scores,
        )
        self._base_sampling_probabilities = self._sampling_probabilities
        self._wall_sampling_sections = None
        if case_crops:
            eligible_targets = targets[~self._val_mask]
            self.target_scales = eligible_targets.std(dim=0, correction=0).clamp_min(1e-6)
        else:
            self.target_scales = reference_targets.std(dim=0).clamp_min(1e-6)
        self._n_train, self._power, self._min_weight = n_train, power, min_weight
        self._sampling_regions = region_masks
        self._persistent_wake_count = int(n_train * persistent_wake_fraction)
        self._near_wall_count = near_wall_count
        self._cell_ids = (torch.as_tensor(data_df["cell_id"].to_numpy(), dtype=torch.long)
                          if load_eddy_viscosity and "cell_id" in data_df else None)
        if self._cell_ids is not None and case_crops:
            self._cell_ids = self._cell_ids[keep]
        self._near_wall_train_idx, self._persistent_wake_idx = self.persistentIndices(
            region_masks, 0, self._persistent_wake_count, seed,
        )
        self._refresh_excluded = self._val_mask.clone()
        self._refresh_excluded[self._persistent_wake_idx] = True
        if case_crops or self._persistent_wake_idx.numel() or validation_batches > 1:
            self.refreshTraining(seed)
        else:
            self.setTraining(train_idx)
        self.setValidation(val_idx)
        if vorticity is not None:
            self.prepareVorticity(region_masks, vorticity, seed)

    def setValidation(self, indices):
        self.val_indices = indices
        self.val_inputs = self._all_inputs[indices]
        self.val_targets = self._all_targets[indices]
        self.val_deficit = self.getDeficit(self.val_targets)
        self.val_wall_distance = self._wall_distance[indices] if self._wall_distance is not None else None

    def validationGroups(self, pool, regions):
        lengths = {case["case_id"]: case["l_ref"] for case in params.CASE_FILES}
        groups = torch.zeros_like(pool)
        offset = 0
        for case, (case_id, near, wake) in enumerate(regions):
            in_case = (pool >= offset) & (pool < offset + len(near))
            local = pool[in_case] - offset
            x = self._all_inputs[pool[in_case], 0] * lengths[case_id]
            region = torch.where(x < 0, 1, 0)
            region[torch.from_numpy(wake)[local]] = 2
            near = torch.from_numpy(near)[local]
            region[near] = torch.where(x[near] < .5, 3, torch.where(x[near] < 3., 4, 5))
            groups[in_case] = 6 * case + region
            offset += len(wake)
        return groups

    def __len__(self):
        return self.train_inputs.shape[0]

    def __getitem__(self, idx):
        return self.train_inputs[idx], self.train_targets[idx]

    def refreshTraining(self, seed):
        self.setTraining(self.drawTraining(seed))

    def drawTraining(self, seed):
        idx = self.sampleIndexes(
            self._all_targets, self._n_train - len(self._persistent_wake_idx), self._power,
            self._min_weight, self._refresh_excluded, torch.Generator().manual_seed(seed),
            probabilities=self._sampling_probabilities,
        )
        return torch.cat((self._near_wall_train_idx, self._persistent_wake_idx, idx))

    def setTraining(self, idx):
        self.train_indices = idx
        self.train_inputs, self.train_targets = self._all_inputs[idx], self._all_targets[idx]
        self.train_crossflow_scores = self._crossflow_sampling_scores[idx]

    def startTrainingRotation(self, batches, seed, state=None):
        initial = self.drawTraining(seed)
        wall_count = len(self._near_wall_train_idx)
        excluded = self._val_mask.clone()
        excluded[initial] = True
        rotations = []
        generator = torch.Generator().manual_seed(seed)
        weights = self._base_sampling_probabilities
        draws = ((initial[:wall_count], weights * self._wall_sampling_gates),
                 (initial[wall_count:], weights)) if wall_count else ((initial, weights),)
        for index, (active, probabilities) in enumerate(draws):
            near_wall = wall_count > 0 and index == 0
            count = len(active)
            candidates = torch.where(~excluded & (probabilities > 0))[0]
            reserve_count = min(2 * count, len(candidates))
            if reserve_count < count:
                raise ValueError("Training rotation needs at least one full set of replacement candidates")
            reserve = candidates[torch.multinomial(probabilities[candidates], reserve_count,
                                                 replacement=False, generator=generator)]
            excluded[reserve] = True
            pool = torch.cat((active, reserve))
            groups = self.validationGroups(pool, self._sampling_regions)
            rotations.append(RollingValidation(pool, groups, count, min(batches, count), seed,
                                               weights=probabilities[pool],
                                               density_bounds=(0.75, 1.5),
                                               uniform_fraction=0.5 if near_wall else 0.0))
        if state is not None:
            if len(state) == len(rotations) and all(
                    torch.equal(saved["pool"], rotation.pool)
                    and len(saved["active"]) == len(rotation.active)
                    and saved["batches"] == len(rotation.batches)
                    for rotation, saved in zip(rotations, state)):
                for rotation, saved in zip(rotations, state):
                    if not rotation.loadStateDict(saved):
                        print("Saved supervised draw is outside the density bounds; restarting that rotation.")
            else:
                print("Supervised pool or batch count changed; starting a new training rotation.")
        self.rolling_training = tuple(rotations)
        self.setTraining(torch.cat([rotation.indices for rotation in rotations]))

    def advanceTraining(self, global_error, wall_error):
        if len(self.rolling_training) == 2:
            wall, global_draw = self.rolling_training
            count = len(wall.active)
            wall.advance(wall_error[:count])
            global_draw.advance(global_error[count:])
        else:
            self.rolling_training[0].advance(global_error)
        self.setTraining(torch.cat([rotation.indices for rotation in self.rolling_training]))

    @torch.no_grad()
    def weightWallSampling(self, model, stencils, seed, *, draw_seed):
        from cfdStencil import cfdMomentumResidual
        from losses import pdeLoss

        if stencils is not None and (self._cell_ids is None or len(self._sampling_regions) != len(stencils)):
            raise ValueError("Wall momentum sampling requires cell IDs and regions for both CFD cases")
        device = next(model.parameters()).device
        if self._wall_sampling_sections is None:
            generator = torch.Generator().manual_seed(seed)
            gates = torch.zeros_like(self._base_sampling_probabilities)
            sections = []
            offset = 0
            for case_id, near_body, _ in self._sampling_regions:
                eligible = torch.from_numpy(near_body) & ~self._val_mask[offset:offset + len(near_body)]
                candidates = torch.where(eligible)[0] + offset
                offset += len(near_body)
                for batch_rows in candidates.split(4096):
                    points = self._all_inputs[batch_rows].to(device)
                    selected, gate = model.wall_geometry.gateValues(points)
                    gates[batch_rows[selected.cpu()]] = gate.cpu().to(gates.dtype)
                candidates = candidates[gates[candidates] > 0]
                x = self._all_inputs[candidates, 0] * model.coordinate_lengths[0]
                case_sections = []
                for name, mask in (("nose", x < 0.5), ("body", (x >= 0.5) & (x < 3.0)),
                                   ("aft", x >= 3.0)):
                    rows = candidates[mask]
                    if len(rows):
                        # ponytail: fixed probes bound refresh cost. Increase coverage if scores are noisy.
                        probe = rows[torch.randperm(len(rows), generator=generator)[:128]]
                        case_sections.append((f"{case_id}/{name}", rows, probe))
                sections.append(case_sections)
            self._wall_sampling_sections = sections
            self._wall_sampling_gates = gates

        probabilities = self._base_sampling_probabilities.clone()
        gates = self._wall_sampling_gates
        for stencil, sections in zip(stencils or (), self._wall_sampling_sections):
            for name, rows, probe in sections:
                batch = stencil.batch(self._cell_ids[probe].numpy(), device, include_wall=True)
                global_loss = pdeLoss(cfdMomentumResidual(model, (batch,), global_only=True)).item()
                combined_loss = pdeLoss(cfdMomentumResidual(model, (batch,))).item()
                if not np.isfinite((global_loss, combined_loss)).all():
                    raise ValueError(f"Nonfinite momentum scores for {name}")
                reduction = global_loss - combined_loss
                improvement = reduction / global_loss if reduction > max(1e-12, global_loss * 1e-6) else 0.0
                probabilities[rows] *= 1.0 + improvement * gates[rows]
                print(f"Wall sampling {name}: global={global_loss:.4g}, combined={combined_loss:.4g}, "
                      f"full-gate weight={1.0 + improvement:.3f}x", flush=True)
        self._near_wall_train_idx, self._persistent_wake_idx = self.persistentIndices(
            self._sampling_regions, self._near_wall_count, self._persistent_wake_count,
            seed, wall_scores=probabilities * gates,
        )
        self._sampling_probabilities = probabilities / probabilities.sum()
        self._refresh_excluded = self._val_mask.clone()
        self._refresh_excluded[self._near_wall_train_idx] = True
        self._refresh_excluded[self._persistent_wake_idx] = True
        self.refreshTraining(draw_seed)

    def prepareVorticity(self, regions, labels, seed):
        self.vorticity_training = []
        self.vorticity_validation = []
        generator = torch.Generator().manual_seed(seed)
        offset = 0
        for case_id, _, wake in regions:
            wake_idx = torch.where(torch.from_numpy(wake))[0] + offset
            offset += len(wake)
            wake_idx = wake_idx[torch.isfinite(labels[wake_idx])]
            validation = wake_idx[self._val_mask[wake_idx]]
            eligible = wake_idx[~self._val_mask[wake_idx]]
            persistent = eligible[self._refresh_excluded[eligible]]
            train = persistent if len(persistent) else eligible
            if not len(train):
                raise ValueError(f"{case_id} has no finite, non-validation wake vorticity targets")
            train_targets = labels[train]
            scale = train_targets.square().mean().sqrt().clamp_min(1e-6)
            self.vorticity_training.append((self._all_inputs[train], train_targets, scale))
            validation = validation[torch.randperm(len(validation), generator=generator)[:256]]
            if len(validation):
                self.vorticity_validation.append((self._all_inputs[validation], labels[validation]))
            print(f"Wake vorticity {case_id}: {len(train):,} training, {len(validation):,} validation points")

    def persistentIndices(self, regions, near_count, wake_count, seed, *, wall_scores=None):
        if not (near_count or wake_count):
            empty = torch.empty(0, dtype=torch.long)
            return empty, empty
        generator = torch.Generator().manual_seed(seed)
        quotas = [divmod(region_count, len(regions)) for region_count in (near_count, wake_count)]
        selected = ([], [])
        offset = 0
        for case_index, (case_id, near_body, wake) in enumerate(regions):
            eligible = ~self._val_mask[offset:offset + len(near_body)]
            for region_index, (name, mask) in enumerate((("near body", near_body), ("wake", wake))):
                quota, extra = quotas[region_index]
                requested = quota + (case_index < extra)
                if not requested:
                    continue
                candidates = torch.from_numpy(mask) & eligible
                candidates = torch.where(candidates)[0]
                if region_index == 0 and wall_scores is not None:
                    scores = wall_scores[candidates + offset]
                    take = min(requested, int((scores > 0).sum()))
                    wall_generator = torch.Generator().manual_seed(seed + case_index)
                    drawn = torch.multinomial(scores, take, replacement=False, generator=wall_generator) if take else candidates[:0]
                else:
                    take = min(requested, len(candidates))
                    drawn = torch.randperm(len(candidates), generator=generator)[:take]
                sampled = candidates[drawn]
                selected[region_index].append(sampled + offset)
                print(f"Persistent training {case_id}, {name}: {take:,}/{requested:,} points")
            offset += len(near_body)
        return tuple(torch.cat(group) if group else torch.empty(0, dtype=torch.long) for group in selected)

    @staticmethod
    def getDeficit(targets_normalized):
        u_over_uref = targets_normalized[:, 0]
        return torch.clamp(1.0 - u_over_uref, min=0.0, max=1.0)

    @staticmethod
    def getCrossflowSamplingScores(targets_normalized):
        values = targets_normalized[:, 1:3]
        if values.shape[0] == 0:
            return values.clone()
        if not torch.isfinite(values).all():
            raise ValueError("Crossflow velocities must be finite")
        raw = values.to(torch.float64)
        scores = torch.zeros_like(raw)
        nonzero = raw != 0
        scores[nonzero] = raw[nonzero].sign() * raw[nonzero].abs().log().abs()
        scale = scores.abs().amax(dim=0, keepdim=True)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return (scores / scale).to(values.dtype)

    @staticmethod
    def validationGen(inputs, targets, numOfTrain, numOfVal, power, seed, min_weight):
        generator = torch.Generator().manual_seed(seed)
        deficit = OpenFOAMDataSet.getDeficit(targets)
        validation_indexes = OpenFOAMDataSet.sampleIndexes(deficit, numOfVal, power, min_weight, None, generator)
        mask = torch.zeros(len(deficit), dtype=bool)
        mask[validation_indexes] = True
        training_indexes = OpenFOAMDataSet.sampleIndexes(targets, numOfTrain, power, min_weight, mask, generator)
        return training_indexes, validation_indexes

    @staticmethod
    def samplingProbabilities(targets, power, min_weight, excluded, field_weights=None, crossflow_scores=None):
        eligible = torch.ones(len(targets), dtype=torch.bool, device=targets.device)
        if excluded is not None:
            eligible &= ~excluded
        if not eligible.any():
            raise ValueError("No eligible points available for sampling")
        if targets.ndim == 2:
            deficit = OpenFOAMDataSet.getDeficit(targets)
            if crossflow_scores is None:
                crossflow_scores = OpenFOAMDataSet.getCrossflowSamplingScores(targets)
            pressure = targets[:, 3].to(torch.float64)
            low, high = pressure[eligible].min(), pressure[eligible].max()
            span = high - low
            pressure = (pressure - low) / torch.where(span > 0, span, torch.ones_like(span))
            default_weights = params.SUPERVISED_SAMPLING_FIELD_WEIGHTS
        else:
            deficit = targets
            if crossflow_scores is None:
                raise ValueError("A deficit vector requires crossflow_scores")
            default_weights = params.SUPERVISED_SAMPLING_FIELD_WEIGHTS[:3]
        if crossflow_scores.shape != (len(targets), 2):
            raise ValueError("crossflow_scores must have shape (N, 2) in [v, w] order")
        columns = [deficit.to(torch.float64), *((crossflow_scores.to(torch.float64) + 1) / 2).unbind(1)]
        if targets.ndim == 2:
            columns.append(pressure)
        weights = torch.as_tensor(default_weights if field_weights is None else field_weights,
                                  dtype=torch.float64, device=targets.device)
        if (weights.shape != (len(columns),) or not torch.isfinite(weights).all()
                or (weights < 0).any() or weights.sum() <= 0):
            raise ValueError("Field weights must be finite, nonnegative, and have a positive sum")
        weights = weights / weights.sum()
        edges = torch.linspace(0, 1, 1000, dtype=torch.float64, device=targets.device)
        probabilities = torch.zeros(len(targets), dtype=torch.float64, device=targets.device)
        for weight, column in zip(weights, columns):
            if not torch.isfinite(column).all():
                raise ValueError("Sampling scores must be finite")
            bins = (torch.bucketize(column.contiguous(), edges, right=True) - 1).clamp(0, len(edges) - 2)
            counts = torch.bincount(bins[eligible], minlength=len(edges) - 1)
            point_weights = counts[bins[eligible]].to(torch.float64).reciprocal()
            probabilities[eligible] += weight * point_weights / point_weights.sum()
        return probabilities / probabilities.sum()

    @staticmethod
    def sampleIndexes(deficit, count, power, min_weight, excluded, generator, crossflow_scores=None, probabilities=None):
        if deficit.ndim == 2 or crossflow_scores is not None or probabilities is not None:
            if count == 0:
                return torch.empty(0, dtype=torch.long, device=deficit.device)
            if probabilities is None:
                probabilities = OpenFOAMDataSet.samplingProbabilities(
                    deficit, power, min_weight, excluded, crossflow_scores=crossflow_scores,
                )
            if excluded is not None:
                probabilities = probabilities.masked_fill(excluded, 0)
            if count > (probabilities > 0).sum().item():
                raise ValueError("Sample count exceeds the number of eligible points")
            return torch.multinomial(probabilities, count, replacement=False, generator=generator)
        num_bins = 1000
        bins = np.linspace(0.0, 1.0, num_bins, endpoint=True)
        fractions = np.array([(bin + 1) ** power + min_weight for bin in bins])
        fractions /= fractions.sum()
        indexes = []
        for i in range(0, len(fractions) - 1, 1):
            points_desired = int(np.ceil(count * fractions[i]))
            available = (deficit >= bins[i]) & (deficit < bins[i + 1])
            if excluded is not None:
                available &= ~excluded
            valid_points = torch.where(available)[0]
            shuffled = torch.randperm(len(valid_points), generator=generator)
            selected_points = valid_points[shuffled[:points_desired]]
            indexes.append(selected_points)
        indexes = torch.cat(indexes)
        return OpenFOAMDataSet.checkNumericalExcess(indexes, count, deficit, excluded, generator)

    @staticmethod
    def checkNumericalExcess(indexArr, target, deficit, mask, generator):
        n = len(indexArr) - target
        length = len(indexArr)
        if n > 0:
            perm = torch.randperm(length, generator=generator)
            indexArr = indexArr[perm[:target]]
        elif n < 0:
            used = torch.zeros(len(deficit), dtype=torch.bool)
            used[indexArr] = True
            if mask is not None:
                used |= mask
            available_idx = torch.where((~used) & (deficit < 0.99))[0]
            perm = torch.randperm(len(available_idx), generator=generator)
            extra_idx = available_idx[perm[:-n]]
            indexArr = torch.cat([indexArr, extra_idx])

        return indexArr
