"""PEtab v2 experiments for a problem whose other tables are PEtab v1.

The measurement and condition tables are PEtab v1: every measurement names a
preequilibration and a simulation condition. What happens in which order, and
when, is declared separately as PEtab v2 experiments: one per simulation
condition, made of periods that each start at a given time and apply
conditions. A condition's changes persist into later periods unless a later
condition changes the same target again (PEtab v2 semantics).

:func:`apply_experiment_periods` maps every experiment onto the three phases an
AMICI ``ExpData`` simulates: preequilibration (the period at ``-inf``),
presimulation (one period before the main one) and the main simulation (the
period of the simulation condition, at ``t = 0``). AMICI's own PEtab v2 import
would instead turn every period change into a model event gated by
per-experiment indicator parameters, which makes the compiled model depend on
the set of experiments.
"""

from dataclasses import dataclass, field

import pandas as pd
import petab.v1 as petab
from petab.v2 import C as C2
from petab.v2.core import Condition, Experiment, ExperimentPeriod


@dataclass
class Experiments:
    """PEtab v2 experiments, and the conditions only they use.

    ``conditions`` holds the conditions of periods that the PEtab v1
    condition table does not cover, written as PEtab v2 change sets.
    """

    experiments: list[Experiment]
    conditions: dict[str, Condition] = field(default_factory=dict)

    def __post_init__(self):
        self._by_id = {e.id: e for e in self.experiments}
        if len(self._by_id) != len(self.experiments):
            raise ValueError("Experiment IDs are not unique.")

    def __getitem__(self, experiment_id: str) -> Experiment:
        return self._by_id[experiment_id]

    def to_df(self) -> pd.DataFrame:
        """The PEtab v2 experiment table."""
        return pd.DataFrame(
            [
                {
                    C2.EXPERIMENT_ID: experiment.id,
                    C2.TIME: period.time,
                    C2.CONDITION_ID: condition_id,
                }
                for experiment in self.experiments
                for period in experiment.sorted_periods
                for condition_id in period.condition_ids or [""]
            ]
        )


def experiments_from_measurements(measurement_df: pd.DataFrame) -> Experiments:
    """One experiment per simulation condition of the measurement table.

    It preequilibrates in the measurements' preequilibration condition, if
    they have one, and applies the simulation condition at ``t = 0``.
    """
    has_preeq = petab.PREEQUILIBRATION_CONDITION_ID in measurement_df
    columns = [petab.SIMULATION_CONDITION_ID] + (
        [petab.PREEQUILIBRATION_CONDITION_ID] if has_preeq else []
    )
    pairs = measurement_df[columns].drop_duplicates()
    duplicated = pairs[petab.SIMULATION_CONDITION_ID].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "Simulation conditions with more than one preequilibration "
            "condition cannot be named after their simulation condition: "
            f"{sorted(pairs.loc[duplicated, petab.SIMULATION_CONDITION_ID].unique())}"
        )

    experiments = []
    for _, row in pairs.iterrows():
        sim_id = row[petab.SIMULATION_CONDITION_ID]
        periods = []
        if has_preeq and not _is_missing(
            row[petab.PREEQUILIBRATION_CONDITION_ID]
        ):
            periods.append(
                ExperimentPeriod(
                    time=C2.TIME_PREEQUILIBRATION,
                    condition_ids=[row[petab.PREEQUILIBRATION_CONDITION_ID]],
                )
            )
        periods.append(ExperimentPeriod(time=0.0, condition_ids=[sim_id]))
        experiments.append(Experiment(id=sim_id, periods=periods))
    return Experiments(experiments)


def apply_experiment_periods(edatas, experiments: Experiments, amici_model):
    """Set up each ``ExpData`` to simulate the periods of its experiment.

    The ``ExpData`` must come from AMICI's PEtab v1 import, which already sets
    the preequilibration and main-simulation phases from the measurement
    table. A period between the two becomes the presimulation: it starts
    from the preequilibration condition's fixed parameters, applies the
    period's changes, and lasts until the main period starts.

    Presimulation shares its parameters with the main simulation, so a
    presimulation period may only change fixed parameters.
    """
    fixed_ids = list(amici_model.get_fixed_parameter_ids())
    for edata in edatas:
        sim_id, _, preeq_id = edata.id.partition("+")
        experiment = experiments[sim_id]
        periods = experiment.sorted_periods

        if experiment.has_preequilibration:
            preeq = periods.pop(0)
            _expect(preeq.condition_ids == [preeq_id], experiment, preeq)
        else:
            _expect(not preeq_id, experiment, None)
        main = periods.pop()
        _expect(
            main.time == 0.0 and main.condition_ids == [sim_id],
            experiment,
            main,
        )
        if not periods:
            continue
        if len(periods) > 1:
            raise NotImplementedError(
                f"Experiment {experiment.id} has {len(periods)} periods "
                "between preequilibration and the main simulation; AMICI "
                "simulates only one (presimulation)."
            )
        (presim,) = periods

        k = list(
            edata.fixed_parameters_pre_equilibration
            if experiment.has_preequilibration
            else amici_model.get_fixed_parameters()
        )
        for condition_id in presim.condition_ids:
            for change in experiments.conditions[condition_id].changes:
                if change.target_id not in fixed_ids:
                    raise ValueError(
                        f"Condition {condition_id} changes "
                        f"{change.target_id}, which is not a fixed "
                        "parameter; presimulation can only change fixed "
                        "parameters."
                    )
                k[fixed_ids.index(change.target_id)] = float(
                    change.target_value
                )
        edata.fixed_parameters_presimulation = tuple(k)
        edata.t_presim = main.time - presim.time


def _expect(ok: bool, experiment: Experiment, period) -> None:
    if not ok:
        raise ValueError(
            f"Experiment {experiment.id} does not match the ExpData built "
            f"from the measurement table (period: {period})."
        )


def _is_missing(value) -> bool:
    return value is None or value == "" or pd.isna(value)
