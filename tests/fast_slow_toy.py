"""A Cobaya model with a slow part and a fast part, for tests/mpi_fast_slow_smoke.py: a theory code of two
parameters that records every calculation it makes (and, apart, every solve of a stage that depends on its first
parameter alone and keeps its last three results), and a likelihood of four further parameters that uses its result."""
import os

from cobaya.likelihood import Likelihood
from cobaya.theory import Theory


# a stage that depends on a alone and keeps its last three results in the process, as CLASS++'s neutrino stage
# keeps its last three solves at a reheating temperature (acquisition.fast_slow.outer)
_STAGE = []


class Slow(Theory):
    params = {"a": None, "b": None}

    def get_can_provide(self):
        return ["slow_value"]

    def calculate(self, state, want_derived=True, **params):
        record = os.environ.get("FAST_SLOW_TOY_RECORD")
        if record:
            with open(f"{record}.{os.getpid()}", "a") as file:
                file.write(f"{params['a']!r} {params['b']!r}\n")
        stage = os.environ.get("FAST_SLOW_TOY_STAGE_RECORD")
        if stage and params["a"] not in _STAGE:
            with open(f"{stage}.{os.getpid()}", "a") as file:
                file.write(f"{params['a']!r}\n")
            _STAGE.insert(0, params["a"])
            del _STAGE[3:]
        state["slow_value"] = -0.5 * (params["a"] ** 2 + params["b"] ** 2)

    def get_slow_value(self):
        return self.current_state["slow_value"]


class Fast(Likelihood):
    params = {"n1": None, "n2": None, "n3": None, "n4": None}

    def get_requirements(self):
        return {"slow_value": None}

    def logp(self, **params):
        return self.provider.get_slow_value() - 0.5 * sum(params[name] ** 2 for name in ("n1", "n2", "n3", "n4"))
