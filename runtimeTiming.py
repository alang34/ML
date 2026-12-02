from time import perf_counter, time

import torch


RUNTIME_COLUMNS = (
    "epoch", "unix_seconds", "session", "active_seconds", "iteration_seconds",
    "train_step_seconds", "validation_seconds", "plot_capture_seconds",
    "status_seconds", "checkpoint_capture_seconds",
    "pool_rescore_seconds", "momentum_batch_seconds", "force_seconds",
    "pde_gradient_seconds", "objective_gradient_seconds",
    "momentum_prepare_seconds",
)


class RuntimeHistory:
    def __init__(self, epochs):
        self.rows = torch.empty((epochs, len(RUNTIME_COLUMNS)), dtype=torch.float64)
        self.count = 0
        self.events = []

    def startSession(self, epoch):
        previous = self.rows[self.count - 1] if self.count else None
        self.session = int(previous[2]) + 1 if previous is not None else 0
        self.active_base = float(previous[3]) if previous is not None else 0.0
        self.first_epoch = epoch
        self.started = perf_counter()

    def logEpoch(self, epoch, start, steps, step_components):
        finished = perf_counter()
        self.rows[self.count] = torch.tensor(
            (epoch, time(), self.session, self.active_base + finished - self.started,
             finished - start, *steps, *step_components), dtype=torch.float64,
        )
        self.count += 1

    def logEvent(self, event):
        self.events.append(event)

    def stateDict(self):
        return {"columns": RUNTIME_COLUMNS, "rows": self.rows[:self.count].clone(), "events": list(self.events)}

    def loadStateDict(self, state):
        if state is None:
            return
        old = state["rows"]
        self.count = min(len(old), len(self.rows))
        columns = {name: i for i, name in enumerate(state["columns"])}
        for index, name in enumerate(RUNTIME_COLUMNS):
            if name in columns:
                self.rows[:self.count, index] = old[:self.count, columns[name]]
            else:
                self.rows[:self.count, index] = float("nan")
        self.events = list(state.get("events", ()))
