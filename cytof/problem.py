import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
import pypesto.objective
import pypesto.objective.jax
import pysb
import pysb.export
from amici.sim.sundials import (
    SteadyStateComputationMode,
    SteadyStateSensitivityMode,
)

from dmm.mechanistic_model import MechanisticModel
from dmm.problem import ParameterBounds, Problem
from dmm.training_helper_funcs import Chi2Objective

from .data import load_dream_data

base_dir = Path(__file__).parents[0]
pysb_dir = base_dir / "pysb"

logger = logging.getLogger("cytof_problem")

BOUNDS = ParameterBounds(
    kdeg=(-4, 0, "log10"),  # [1/[t]]
    eq=(-4, 4, "log10"),  # [[c]]
    kcat=(-3, 3, "log10"),  # [1/([t]*[c])]
    scale=(-2, 3, "log10"),  # [1/[c]]
    offset=(-4, 3, "log10"),  # [[c]]
    kw=(-3, 3, "log10"),  # [1/[c]]
    bact=(-5, 3, "log10"),  # [1]
)


class CytofProblem(Problem):
    @property
    def bounds(self) -> ParameterBounds:
        return BOUNDS

    def load_pysb(self) -> pysb.Model:
        mechanistic_model = MechanisticModel(self.model_name)

        model = mechanistic_model.construct_pysb(self.model_name)

        pysb_dir.mkdir(exist_ok=True, parents=True)
        pysb_file = pysb_dir / f"{model.name}.py"
        with open(pysb_file, "w") as file:
            logger.debug(f"writing pysb model to {pysb_file}")
            file.write(pysb.export.export(model, "pysb_flat"))

        return model

    def apply_solver_settings(self, solver):
        solver.set_max_steps(int(2e4))
        solver.set_newton_max_steps(int(100))
        solver.set_absolute_tolerance(1e-10)
        solver.set_relative_tolerance(1e-10)
        solver.set_absolute_tolerance_steady_state(1e-6)
        solver.set_relative_tolerance_steady_state(1e-6)
        solver.set_newton_step_steady_state_check(True)

    def apply_objective_settings(self, objective, n_threads: int = 1):
        amiobjective = None
        if isinstance(objective, pypesto.objective.AmiciObjective):
            amiobjective = objective
        elif isinstance(objective, pypesto.objective.AggregatedObjective):
            amiobjective = next(
                (
                    obj
                    for obj in objective._objectives
                    if isinstance(obj, pypesto.objective.AmiciObjective)
                ),
                None,
            )
        elif isinstance(objective, pypesto.objective.jax.JaxObjective):
            base_objective = objective.base_objective
            if isinstance(
                base_objective, pypesto.objective.AggregatedObjective
            ):
                amiobjective = next(
                    (
                        obj
                        for obj in base_objective._objectives
                        if isinstance(obj, pypesto.objective.AmiciObjective)
                    ),
                    None,
                )
            elif isinstance(base_objective, pypesto.objective.AmiciObjective):
                amiobjective = base_objective
        elif isinstance(objective, Chi2Objective):
            amiobjective = objective.base_objective

        if amiobjective is None:
            logger.warning(
                "could not identify suitable objective function, settings were not applied."
            )
            return

        amiobjective.guess_steadystate = False
        amiobjective.n_threads = n_threads
        self.apply_solver_settings(amiobjective.amici_solver)
        amiobjective.amici_model.set_steady_state_sensitivity_mode(
            SteadyStateSensitivityMode.newtonOnly
        )
        amiobjective.amici_model.set_steady_state_computation_mode(
            SteadyStateComputationMode.integrationOnly
        )

        for e in amiobjective.edatas:
            # we do not want to reinitialize EGFR (or really anything else)
            e.reinitialize_fixed_parameter_initial_states = False
            fp = list(e.fixed_parameters)
            if (
                "__" in e.id.split("+")[0]
                and e.id.split("+")[0].split("__")[1] != "full"
            ):  # perturbation conditions only
                if (
                    "EGF_0"
                    in amiobjective.amici_model.get_fixed_parameter_ids()
                ):
                    fp[
                        amiobjective.amici_model.get_fixed_parameter_ids().index(
                            "EGF_0"
                        )
                    ] = 0
                if (
                    "serum_0"
                    in amiobjective.amici_model.get_fixed_parameter_ids()
                ):
                    fp[
                        amiobjective.amici_model.get_fixed_parameter_ids().index(
                            "serum_0"
                        )
                    ] = 0
                e.fixed_parameters_presimulation = tuple(fp)
                e.t_presim = 15

    @staticmethod
    def load_preprocess_petab_tables(
        model,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        return load_dream_data(model)

    @property
    def base_dir(self) -> Path:
        return base_dir
