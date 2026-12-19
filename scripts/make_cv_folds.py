"""Regenerate the stratified cross-validation folds in ``common.CV_FOLDS``.

The folds are built by walking the ``cytof_dynamic`` deviation ranking in
serpentine order, so each fold spans the whole range of trajectory deviation
rather than concentrating the hardest lines in one fold.

This replaces an earlier design that held out a single cell line per split and
chose those lines as the most deviant ones.  That selection was unstable - under
resampling the fifth slot was a coin flip - and the chosen lines turned out to be
significantly extreme in the baseline panel factor (mean |z| 1.29 against 0.86 for
all lines, p = 0.015), i.e. they were picked in part for measurement gain rather
than for biology.  Here every training line is validated exactly once.

Usage::

    python scripts/make_cv_folds.py [--data dream_cytof] [--folds 10]

Prints a balance report and the ``CV_FOLDS`` literal to paste into common.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.impute import KNNImputer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cytof import get_samples  # noqa: E402
from dmm.config_options import Conf  # noqa: E402
from dmm.feature_selection import (  # noqa: E402
    contextualize_measurements,
    harmonise_cytof_dynamic,
)
from util import load_petab_base_files  # noqa: E402

MODEL = "EGFR_MAPK__logobs"


def deviation(data: str) -> pd.Series:
    """Mean squared deviation from the mean trajectory, per cell line."""
    files = load_petab_base_files(Conf(model=MODEL, data=data))
    # the DREAM subchallenge-4 test lines are fixed externally and never folded
    samples = sorted(get_samples(data)[:-5])
    mat, _ = contextualize_measurements(
        measurement_table=files["measurement_table"],
        observable_table=files["observable_table"],
        contextualization="cytof_dynamic",
        samples=samples,
        impute=False,
    )
    mat = harmonise_cytof_dynamic(mat)
    mat = mat.loc[:, mat.notna().sum(axis=0) >= 3]
    mat = pd.DataFrame(
        KNNImputer().fit_transform(mat), columns=mat.columns, index=mat.index
    )
    mat = mat.dropna(how="any", axis=1)
    return (
        ((mat - mat.mean(axis=0)) ** 2)
        .mean(axis=1)
        .sort_values(ascending=False)
    )


def assign_folds(ranking: pd.Index, n_folds: int) -> dict[str, list[str]]:
    """Serpentine assignment down a ranking, so every fold spans its full range."""
    fold = {}
    for i, line in enumerate(ranking):
        cycle, position = divmod(i, n_folds)
        fold[line] = position if cycle % 2 == 0 else n_folds - 1 - position
    series = pd.Series(fold)
    return {
        f"fold{k}": sorted(series[series == k].index) for k in range(n_folds)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="dream_cytof")
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()

    dev = deviation(args.data)
    folds = assign_folds(dev.index, args.folds)

    print(f"{len(dev)} training lines -> {args.folds} folds\n")
    print(f"{'fold':<8}{'n':>3}{'dev mean':>11}{'dev min':>10}{'dev max':>10}")
    for name, lines in folds.items():
        d = dev[lines]
        print(
            f"{name:<8}{len(lines):3d}{d.mean():11.3f}{d.min():10.3f}{d.max():10.3f}"
        )

    from scipy import stats

    p = stats.kruskal(*[dev[lines] for lines in folds.values()]).pvalue
    print(
        f"\ndeviation balance across folds: Kruskal-Wallis p = {p:.3f} (high is balanced)"
    )
    used = [line for lines in folds.values() for line in lines]
    print(
        f"every line validated exactly once: {len(used) == len(set(used)) == len(dev)}"
    )

    print("\nCV_FOLDS = {")
    for name, lines in folds.items():
        print(f'    "{name}": [')
        for line in lines:
            print(f'        "{line}",')
        print("    ],")
    print("}")


if __name__ == "__main__":
    main()
