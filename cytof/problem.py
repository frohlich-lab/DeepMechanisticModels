import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
import petab.v1 as petab
import pypesto.objective
import pypesto.objective.jax
import pysb
import pysb.export
from amici.sim.sundials import (
    SteadyStateComputationMode,
    SteadyStateSensitivityMode,
)
from petab.v2.core import Change, Condition, Experiment, ExperimentPeriod

from dmm.experiments import Experiments, apply_experiment_periods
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

#: Start of the pre-treatment: inhibitors are added 15 min before the cells
#: are stimulated at t = 0. Time courses without inhibitor get the same
#: 15 min with nothing added.
PRETREATMENT_START = -15.0
#: Condition parameters that are switched on only at stimulation (t = 0).
STIMULI = ("EGF_0", "serum_0")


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

        if amiobjective.amici_object_builder is None:
            raise ValueError(
                "The objective has no PEtab problem to take experiments from."
            )
        for e in amiobjective.edatas:
            # Conditions change parameters; they do not reset states
            # (as in PEtab v2). In particular, the *_eq fixed parameters must
            # not reinitialize the species after preequilibration.
            e.reinitialize_fixed_parameter_initial_states = False
        apply_experiment_periods(
            amiobjective.edatas,
            self.experiments(amiobjective.amici_object_builder.petab_problem),
            amiobjective.amici_model,
        )

    def experiments(self, petab_problem: petab.Problem) -> Experiments:
        """PEtab v2 experiments with the 15-min pre-treatment.

        Every time course in which EGF is added at t = 0 starts with a
        pre-treatment period at ``PRETREATMENT_START``. It applies the
        changes of the time course's condition except the stimuli: the
        inhibitor, if there is one. The stimuli follow at t = 0.
        """
        experiments = super().experiments(petab_problem)
        conditions = petab_problem.condition_df
        if "EGF_0" not in conditions.columns:
            return experiments

        pretreated, pretreatment_conditions = [], {}
        for experiment in experiments.experiments:
            if not experiment.has_preequilibration:
                pretreated.append(experiment)
                continue
            preeq, main = experiment.sorted_periods
            (preeq_id,) = preeq.condition_ids
            (main_id,) = main.condition_ids
            before, after = conditions.loc[preeq_id], conditions.loc[main_id]
            if after["EGF_0"] == before["EGF_0"]:
                pretreated.append(experiment)
                continue

            changes = [
                Change(target_id=target, target_value=after[target])
                for target in conditions.columns
                if target not in STIMULI
                and after[target] != before[target]
                and not (pd.isna(after[target]) and pd.isna(before[target]))
            ]
            condition_ids = []
            if changes:
                condition_id = f"{main_id}__pretreatment"
                pretreatment_conditions[condition_id] = Condition(
                    id=condition_id, changes=changes
                )
                condition_ids = [condition_id]
            pretreated.append(
                Experiment(
                    id=experiment.id,
                    periods=[
                        preeq,
                        ExperimentPeriod(
                            time=PRETREATMENT_START,
                            condition_ids=condition_ids,
                        ),
                        main,
                    ],
                )
            )
        return Experiments(pretreated, pretreatment_conditions)

    @staticmethod
    def load_preprocess_petab_tables(
        model,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        return load_dream_data(model)

    @property
    def base_dir(self) -> Path:
        return base_dir
