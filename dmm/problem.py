from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import amici.sim.sundials
import petab.v1 as petab
import pypesto
import pysb

from dmm.experiments import Experiments, experiments_from_measurements


@dataclass
class ParameterBounds:
    kdeg: Tuple[float, float, str]  # degradation rate
    eq: Tuple[float, float, str]  # equilibrium level
    kcat: Tuple[
        float, float, str
    ]  # baseline catalytic rate of the reverse reaction
    scale: Tuple[float, float, str]  # scaling factor for observables
    offset: Tuple[float, float, str]  # offset for observables
    kw: Tuple[
        float, float, str
    ]  # scale factor for effectors in the forward reaction
    bact: Tuple[
        float, float, str
    ]  # baseline activation rate of the forward reaction

    def __getitem__(self, item):
        return getattr(self, item)


@dataclass
class Problem(object):
    model_name: str

    @abstractmethod
    def load_pysb(self) -> pysb.Model:
        ...

    @abstractmethod
    def apply_solver_settings(self, solver: amici.sim.sundials.AmiciSolver):
        ...

    @abstractmethod
    def apply_objective_settings(
        self, objective: pypesto.ObjectiveBase, n_threads: int = 1
    ):
        ...

    def experiments(self, petab_problem: petab.Problem) -> Experiments:
        """The problem's PEtab v2 experiments.

        By default, every simulation condition preequilibrates in its
        measurements' preequilibration condition and starts at ``t = 0``.
        """
        return experiments_from_measurements(petab_problem.measurement_df)

    @property
    @abstractmethod
    def bounds(self) -> ParameterBounds:
        ...

    @property
    @abstractmethod
    def base_dir(self) -> Path:
        ...

    @property
    def amici_dir(self) -> Path:
        return self.base_dir / "amici_models"
