import torch
from .param_counter import count_parameters


class FairnessLedger:
    def __init__(self, param_tol=0.05):
        self.rows = []
        self.param_tol = param_tol
    def add(self, name, model, samples, notes=""):
        params = count_parameters(model)
        self.rows.append({"method": name, "params": params, "samples": samples, "notes": notes})
    def match_ok(self, ref_params):
        for r in self.rows:
            if abs(r["params"] - ref_params)/ref_params > self.param_tol:
                return False
        return True