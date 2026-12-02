import torch


class RollingValidation:
    def __init__(self, pool, groups, count, batches, seed, weights=None, density_bounds=None,
                 uniform_fraction=0.0):
        self.pool, self.groups, self.seed = pool, groups, seed
        self.weights = weights
        self.uniform_fraction = uniform_fraction
        self.active = torch.arange(count)
        self.batches = self.active.tensor_split(batches)
        self.release_at = torch.zeros(len(pool), dtype=torch.long)
        self.step = 0
        self.region_floor = self.region_cap = None
        if density_bounds is not None:
            floor, cap = density_bounds
            initial_counts = torch.bincount(groups[:count], minlength=int(groups.max()) + 1)
            self.region_floor = (initial_counts * floor).ceil().long()
            self.region_cap = (initial_counts * cap).floor().long()

    @property
    def indices(self):
        return self.pool[self.active]

    def advance(self, point_error):
        # Each batch is a view of active pool IDs and changes when rotated.
        batch = self.batches[self.step % len(self.batches)]
        group = self.groups[self.active]
        group_count = int(self.groups.max()) + 1
        count = torch.bincount(group, minlength=group_count)
        error = point_error.square().nan_to_num(nan=0.0, posinf=0.0)
        mean_error = torch.bincount(group, weights=error, minlength=group_count) / count.clamp_min(1)
        available = self.release_at <= self.step
        available[self.active] = False
        candidates = torch.where(available)[0]
        candidate_groups = self.groups[candidates]
        base = (self.weights[candidates] if self.weights is not None
                else torch.ones(len(candidates)))
        capacity = torch.bincount(candidate_groups, weights=base, minlength=group_count)
        # Keep an exploration weight for every region, including unsampled regions.
        priorities = 0.2 + 0.8 * mean_error / mean_error.max().clamp_min(1e-12)
        weights = priorities[candidate_groups] * (base / capacity[candidate_groups])
        generator = torch.Generator().manual_seed(self.seed + self.step)
        if self.region_cap is None:
            replacement = candidates[torch.multinomial(weights, len(batch), replacement=False, generator=generator)]
        else:
            eligible = weights > 0
            candidates, weights = candidates[eligible], weights[eligible]
            size = min(len(batch), len(candidates))
            uniform_size = int(size * self.uniform_fraction)
            uniform = candidates[:0]
            if uniform_size:
                indices = torch.randperm(len(candidates), generator=generator)[:uniform_size]
                uniform = candidates[indices]
                weights[indices] = 0
            weighted_size = size - uniform_size
            weighted = (candidates[torch.multinomial(weights, weighted_size, replacement=False, generator=generator)]
                        if weighted_size else candidates[:0])
            replacement = torch.cat((uniform, weighted)) if uniform_size else weighted
            replacement = self.limitDensity(batch, replacement, candidates, count, generator)
        self.release_at[batch] = self.step + len(self.batches)
        batch.copy_(replacement)
        self.step += 1

    def limitDensity(self, outgoing, proposed, candidates, count, generator):
        staying = count - torch.bincount(self.groups[outgoing], minlength=len(count))
        needed = (self.region_floor - staying).clamp_min(0).tolist()
        room = (self.region_cap - staying).tolist()
        shuffled = candidates[torch.randperm(len(candidates), generator=generator)]
        options = torch.cat((proposed, shuffled, outgoing))
        options = list(zip(options.tolist(), self.groups[options].tolist()))
        chosen = []
        selected = set()
        # Fill floors first, retaining an outgoing point if its region has no replacement.
        for limits, slots in ((needed, sum(needed)), (room, len(outgoing))):
            target_size = min(len(chosen) + slots, len(outgoing))
            if len(chosen) == target_size:
                continue
            for point, region in options:
                if limits[region] > 0 and point not in selected:
                    chosen.append(point)
                    selected.add(point)
                    if limits is needed:
                        needed[region] -= 1
                    room[region] -= 1
                    if len(chosen) == target_size:
                        break
        if len(chosen) == len(outgoing):
            return self.active.new_tensor(chosen)
        raise RuntimeError("Could not fill the rolling training batch within its regional density limits")

    def stateDict(self):
        return dict(pool=self.pool, active=self.active, release_at=self.release_at,
                    step=self.step, batches=len(self.batches))

    def loadStateDict(self, state):
        if (not torch.equal(state["pool"], self.pool) or len(state["active"]) != len(self.active)
                or state["batches"] != len(self.batches)):
            return False
        if self.region_cap is not None:
            count = torch.bincount(self.groups[state["active"]], minlength=len(self.region_cap))
            if ((count < self.region_floor) | (count > self.region_cap)).any():
                return False
        self.active.copy_(state["active"])
        self.release_at.copy_(state["release_at"])
        self.step = state["step"]
        return True


def getErrorDeficit(val_deficit, point_error):
    return torch.stack([val_deficit, point_error], dim=1)

def validation(model, val_inputs, val_targets, val_deficit, epoch, wake_threshold=0.05, *,
               prepared=None, prediction=None):
    pred = prediction
    if pred is None:
        pred = model(val_inputs, prepared=prepared) if prepared is not None else model(val_inputs)
    l2_error = torch.norm(pred - val_targets, dim=0) / torch.norm(val_targets, dim=0)
    point_error = torch.norm(pred - val_targets, dim=1)

    wake_mask = val_deficit > wake_threshold
    freestream_mask = ~wake_mask

    def segregateError(mask):
        return point_error.masked_fill(~mask, 0).sum() / mask.sum()

    wake_error = segregateError(wake_mask)
    freestream_error = segregateError(freestream_mask)
    overall_error = point_error.mean()

    row = torch.hstack([
        l2_error.new_tensor([epoch], dtype=torch.float32),
        l2_error, torch.stack([wake_error, freestream_error, overall_error]),
    ])

    extras = {
        "pred": pred.detach().cpu(),
        "target": val_targets.detach().cpu(),
        "error_deficit_pairs": getErrorDeficit(val_deficit, point_error).detach().cpu()}

    return row.detach().cpu(), extras
