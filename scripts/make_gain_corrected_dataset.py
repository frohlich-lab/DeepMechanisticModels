"""Build the ``dream_cytof_gaincorr`` PEtab tables from ``dream_cytof``.

The 37-marker CyTOF panel at t = 0 has a dominant first principal component that
behaves as a per-cell-line multiplicative gain on the raw (pre-asinh) signal
rather than as biology: it tracks overall staining level, it is shared across
markers with uniformly signed loadings, and a multiplicative model beats an
additive one on the measured slopes by dAIC = -193.

This script removes it.  For each cell line and each of the four fitted
observables it solves for the gain ``g`` that would put the line's baseline back
on the panel-average level, then rescales every measurement of that observable
for that line by ``g`` on the raw scale::

    raw  = sinh(y) - 1          # the CyTOF transform is asinh(x + 1)
    y'   = asinh(raw / g + 1)

Gains are **out of sample**.  For a training line the factor and its calibration
are refitted on the other 57 training lines and projected onto the held-out one
(leave-one-out); for a held-out test line they are fitted on all 58 training
lines and projected.  No line's own data informs its own correction.

Only the four fitted observables are touched.  Note these are also four of the
encoder's inputs -- the measurement table has no separate ``p.HER2``/``p.ERK``/
``p.MEK``/``p.p90RSK`` rows -- so correcting them changes inputs and targets
alike, which is intended.

Usage::

    python scripts/make_gain_corrected_dataset.py            # both models
    python scripts/make_gain_corrected_dataset.py --check    # verify, write nothing
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import KNNImputer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Wildcards, training_samples  # noqa: E402
from cytof import get_samples  # noqa: E402
from dmm.config_options import Conf  # noqa: E402
from dmm.feature_selection import load_data  # noqa: E402
from util import load_petab_base_files  # noqa: E402

SOURCE_DATA = "dream_cytof"
TARGET_DATA = "dream_cytof_gaincorr"
MODELS = ("EGFR_MAPK__logobs", "EGFR_MAPK__logobs_tegfr_aggavg")

# the four fitted observables, and the panel channel each corresponds to
OBSERVABLES = (
    "pERBB2_Y1248_obs",
    "pERK_Y204_obs",
    "pMEK_S222_obs",
    "pRPS6KA1_S380_obs",
)

FLOOR = np.arcsinh(1.0)  # asinh(x + 1) at x = 0


def _panel(samples: list[str], petab_base: dict) -> pd.DataFrame:
    panel, _, _, _ = load_data(
        contextualization="cytof_init",
        samples=samples,
        features=None,
        **petab_base,
    )
    return panel


def fit_project(panel: pd.DataFrame, train: list[str]) -> pd.Series:
    """Impute, centre and fit PC1 on ``train`` only; project every line onto it."""
    imputer = KNNImputer().fit(panel.loc[train])
    imputed = pd.DataFrame(
        imputer.transform(panel), index=panel.index, columns=panel.columns
    )
    centred = imputed - imputed.loc[train].mean()
    _, _, vt = np.linalg.svd(
        centred.loc[train].to_numpy(float), full_matrices=False
    )
    loading = pd.Series(vt[0], index=centred.columns)
    if loading.sum() < 0:  # sign convention: positive loadings
        loading = -loading
    return pd.Series(
        centred[loading.index].to_numpy(float) @ loading.to_numpy(float),
        index=centred.index,
    )


def gains_for_line(
    factor: pd.Series,
    baselines: dict[str, pd.Series],
    train: list[str],
    line: str,
) -> dict[str, float]:
    """Gain per observable that puts ``line``'s baseline back on the panel average."""
    out = {}
    for obs, baseline in baselines.items():
        paired = pd.concat(
            [baseline.rename("y"), factor.rename("f")], axis=1
        ).dropna()
        fitted = paired.loc[[i for i in paired.index if i in train]]
        slope = stats.linregress(fitted.f, fitted.y).slope
        if line not in baseline.index or not np.isfinite(
            factor.get(line, np.nan)
        ):
            continue
        y0 = baseline[line]
        raw = np.sinh(y0) - 1.0
        # where the baseline would sit with the factor's contribution removed
        corrected = np.sinh(max(y0 - factor[line] * slope, FLOOR + 1e-9)) - 1.0
        if raw > 1e-9 and corrected > 1e-9:
            out[obs] = raw / corrected
    return out


def compute_gains(petab_base: dict, measurements: pd.DataFrame) -> dict:
    """Out-of-sample gains: leave-one-out for training lines, projected for test lines."""
    all_samples = list(get_samples(SOURCE_DATA))
    train = training_samples(Wildcards(SOURCE_DATA, "all"))
    panel = _panel(all_samples, petab_base)

    obs_rows = measurements[measurements.observableId.isin(OBSERVABLES)]
    baselines = {
        obs: obs_rows[(obs_rows.observableId == obs) & (obs_rows.time == 0)]
        .groupby("line")
        .measurement.mean()
        for obs in OBSERVABLES
    }

    gains: dict[tuple[str, str], float] = {}
    for i, line in enumerate(train, 1):
        others = [s for s in train if s != line]
        factor = fit_project(panel, others)
        for obs, g in gains_for_line(factor, baselines, others, line).items():
            gains[(line, obs)] = g
        print(
            f"  leave-one-out {i}/{len(train)}  {line}", end="\r", flush=True
        )
    print(f"  leave-one-out complete: {len(gains)} gains" + " " * 20)

    factor = fit_project(panel, train)
    n_loo = len(gains)
    for line in all_samples:
        if line in train:
            continue
        for obs, g in gains_for_line(factor, baselines, train, line).items():
            gains[(line, obs)] = g
    print(f"  projected onto held-out lines: {len(gains) - n_loo} gains")
    return gains


def correct(measurements: pd.DataFrame, gains: dict) -> pd.DataFrame:
    """Apply gains ROW-WISE by (line, observable).

    Not by a key join: the table has ~1,500 duplicate
    (observableId, preequilibration, simulationCondition, time) groups -- replicate
    time courses -- whose measurements differ, so a join would corrupt them.
    """
    g = np.array(
        [
            gains.get((line, obs), np.nan)
            for line, obs in zip(measurements.line, measurements.observableId)
        ],
        dtype=float,
    )
    selected = (
        measurements.observableId.isin(OBSERVABLES).to_numpy()
        & np.isfinite(g)
        & (g > 0)
    )
    # Invert only the rows being corrected.  The table also holds measurements on
    # other scales (non-CyTOF measurement types) where sinh overflows to inf, so
    # those rows must not be round-tripped at all.
    values = measurements.measurement.to_numpy(float).copy()
    raw = np.sinh(values[selected]) - 1.0
    values[selected] = np.arcsinh(np.maximum(raw / g[selected], 0.0) + 1.0)
    out = measurements.copy()
    out["measurement"] = values
    n_obs = int(measurements.observableId.isin(OBSERVABLES).sum())
    print(f"  corrected {int(selected.sum()):,} of {n_obs:,} observable rows")
    return out.drop(columns=["line"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare against existing output instead of writing",
    )
    args = parser.parse_args()

    for model in args.models:
        print(f"\n=== {model} ===")
        conf = Conf(model=model, data=SOURCE_DATA)
        petab_base = load_petab_base_files(conf)
        petab_base.pop("condition_table", None)

        src = Path(str(petab_base["measurement_table"]))
        measurements = pd.read_csv(
            Path("data") / f"{model}__{SOURCE_DATA}__measurements.tsv",
            sep="\t",
            low_memory=False,
        )
        measurements["line"] = (
            measurements["preequilibrationConditionId"]
            .astype(str)
            .str.split("__")
            .str[0]
        )

        gains = compute_gains(petab_base, measurements)
        out = correct(measurements, gains)

        dest = Path("data") / f"{model}__{TARGET_DATA}__measurements.tsv"
        if args.check:
            if not dest.exists():
                print(f"  {dest.name} does not exist - nothing to check")
                continue
            have = pd.read_csv(dest, sep="\t", low_memory=False)
            delta = np.nanmax(
                np.abs(
                    have.measurement.to_numpy() - out.measurement.to_numpy()
                )
            )
            print(f"  max |delta| vs existing {dest.name}: {delta:.2e}")
        else:
            out.to_csv(dest, sep="\t", index=False)
            for part in ("conditions", "observables"):
                shutil.copy(
                    Path("data") / f"{model}__{SOURCE_DATA}__{part}.tsv",
                    Path("data") / f"{model}__{TARGET_DATA}__{part}.tsv",
                )
            print(f"  wrote {model}__{TARGET_DATA}__*.tsv")
        del src


if __name__ == "__main__":
    main()
