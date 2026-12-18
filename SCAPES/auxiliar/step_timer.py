"""Where the time of one generation step goes. A StepTimer is read by FlowInference.generate_step and FlowModel.generate, which call
lap("name") when a phase ends; the time since the previous lap is added to that name. Disabled (the default) it does nothing, so it costs
nothing in normal use. Enabled on a GPU it waits for the GPU at every lap, so that each phase gets its own time (this slows the step a little)."""
import time

import torch


class StepTimer:
    def __init__(self, device=None):
        self.device = torch.device(device) if device is not None else None
        self.enabled = False
        self.ms = {}
        self._t = 0.0

    def _now(self):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def reset(self):
        if self.enabled:
            self.ms = {}
            self._t = self._now()

    def lap(self, name):
        if self.enabled:
            t = self._now()
            self.ms[name] = self.ms.get(name, 0.0) + 1000 * (t - self._t)
            self._t = t
