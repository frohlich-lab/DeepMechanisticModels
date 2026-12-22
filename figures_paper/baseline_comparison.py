"""DMM vs. reference models on held-out cell lines (Fig. 1C).

- per-(cell line x condition x observable) RMSE of the DMM, the mechanistic
  controls (``avg_model``, ``sample``) and the regression baselines
- paired Wilcoxon signed-rank tests of the DMM against each of them
- a model-free reference, the mean measured trajectory of the training
  lines, compared with the negative control (``avg_model``)
- the measurement noise floor, estimated from replicate measurements

Run as a script to print the noise floor and, where the aggregated
evaluation outputs exist, the paired tests:

    python -m figures_paper.baseline_comparison
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import petab.v1 as petab
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from common import (  # noqa: E402
    MEASUREMENTS_FILE,
    OBSERVABLES_FILE,
    REGRESSION_MODES,
    Wildcards,
    evaluations_dir,
    test_samples,
    training_samples,
)

COMBO = ["cell_line", "condition", "observable"]
MECHANISTIC_REFS = ["DMM", "avg_model", "sample"]
BASELINES = ["avg_model", *REGRESSION_MODES, "sample"]
# Model-free reference: the mean measured trajectory of the training lines.
# Reported next to the negative control, outside the Holm family of BASELINES.
DATA_AVERAGE = "data_average"

# Which held-out predictions count as "test". The models of split "all" are
# trained on all 58 training lines and predict the five test lines; each CV
# split holds out one training line, and those lines also informed the
# choice of hyperparameters.
HELDOUT_SPLITS = {
    "test": ["all"],
    "cv+test": None,  # every split's held-out line (Fig. 1C before revision)
}


# ── Measurement noise floor ───────────────────────────────────────────


def load_scored_measurements(
    model: str = "EGFR_MAPK__logobs",
    data: str = "dream_cytof",
    cell_lines=None,
) -> pd.DataFrame:
    """CyTOF measurements the mechanistic models are scored on.

    One row per replicate measurement of a model observable, on the PEtab
    measurement scale (cell-averaged arcsinh-transformed intensities, as in
    ``data/cytof.csv``). Full-medium conditions are not scored and dropped.
    """
    observables = pd.read_csv(
        OBSERVABLES_FILE.format(model=model, data=data), sep="\t", index_col=0
    )
    meas = pd.read_csv(
        MEASUREMENTS_FILE.format(model=model, data=data),
        sep="\t",
        index_col=0,
        dtype={"date": str, "time_course": str},
    )
    meas = meas[
        (meas["measurementType"] == "cytof")
        & meas[petab.OBSERVABLE_ID].isin(observables.index)
        & meas[petab.MEASUREMENT].notna()
        & ~meas[petab.SIMULATION_CONDITION_ID].str.endswith("__full")
    ]
    meas = meas.assign(
        cell_line=meas[petab.PREEQUILIBRATION_CONDITION_ID],
        condition=meas[petab.SIMULATION_CONDITION_ID].str.split("__").str[1],
        observable=meas[petab.OBSERVABLE_ID],
    )
    if cell_lines is not None:
        meas = meas[meas["cell_line"].isin(cell_lines)]
    return meas[
        [*COMBO, petab.TIME, "date", "time_course", petab.MEASUREMENT]
    ].reset_index(drop=True)


def replicate_pairs(meas: pd.DataFrame) -> pd.DataFrame:
    """Pairs of measurements of one cell line, condition, observable and time.

    Each cell line was measured on a single date, as two interleaved time
    courses (A and B) that share the 0-min point under every condition and
    the 9-min point under EGF; each shared point gives one A-B pair. A few
    lines were measured as two complete sets (same date and time-course
    label, separate files); these give one pair per time point within a time
    course. Where both occur at one point (A, A, B, B), which A belongs with
    which B is unknown, so only the within-time-course pairs are used there.
    """
    point = COMBO + [petab.TIME]

    n_per_course = meas.groupby(point + ["time_course"])[
        petab.MEASUREMENT
    ].transform("size")
    if n_per_course.max() > 2:
        raise ValueError("expected at most two sets per time course")
    sets = (
        meas[n_per_course == 2]
        .groupby(point + ["time_course"])[petab.MEASUREMENT]
        .agg(["first", "last"])
    )
    set_pairs = (
        (sets["first"] - sets["last"])
        .rename("difference")
        .reset_index()
        .assign(pairing="replicate set")
    )

    courses = meas.groupby(point)["time_course"].agg(
        lambda s: "".join(sorted(s))
    )
    ab = (
        meas.set_index(point)
        .loc[courses[courses == "AB"].index]
        .pivot_table(
            index=point, columns="time_course", values=petab.MEASUREMENT
        )
    )
    ab_pairs = (
        (ab["A"] - ab["B"])
        .rename("difference")
        .reset_index()
        .assign(time_course="A-B", pairing="time course A vs B")
    )
    return pd.concat([ab_pairs, set_pairs], ignore_index=True)


def noise_floor(pairs: pd.DataFrame, by=None) -> pd.DataFrame:
    """Noise SD of a single measurement, pooled over replicate pairs.

    For a pair, E[(x1 - x2)^2] = 2 sigma^2, so sigma = sqrt(mean(d^2) / 2):
    the RMSE, pooled over all measurements, that predicting every expected
    value exactly would still incur. The RMSE between the two replicates
    themselves is sqrt(2) sigma. ``robust_sigma`` is the MAD-based estimate.
    """
    groups = pairs.groupby(by) if by else [("all", pairs)]
    rows = []
    for key, grp in groups:
        msd = np.mean(np.square(grp["difference"]))
        mad = np.median(np.abs(grp["difference"]))
        rows.append(
            {
                **dict(zip(by or ["pairs"], np.atleast_1d(key))),
                "n_pairs": len(grp),
                "n_cell_lines": grp["cell_line"].nunique(),
                "sigma": np.sqrt(msd / 2),
                "robust_sigma": 1.4826 * mad / np.sqrt(2),
                "replicate_rmse": np.sqrt(msd),
            }
        )
    return pd.DataFrame(rows)


def combo_noise_floor(
    pairs: pd.DataFrame, meas: pd.DataFrame, n_draws: int = 1000, seed=0
) -> np.ndarray:
    """Median per-combo RMSE of a model that predicts every expected value.

    The boxes in Fig. 1C are per-combo RMSEs and are summarized by their
    median, so the pooled sigma is not the right floor for them: replicate
    differences are heavy-tailed, and a median of per-combo RMSEs lies below
    the pooled RMS. Here, each combo in ``meas`` gets as many residuals as it
    has measurements, drawn with replacement from the replicate noise
    (d / sqrt(2)). Returns the median per-combo RMSE of each draw.
    """
    rng = np.random.default_rng(seed)
    noise = pairs["difference"].to_numpy() / np.sqrt(2)
    sizes = meas.groupby(COMBO).size().to_numpy()
    draws = rng.choice(noise, size=(n_draws, sizes.sum()))
    ends = np.cumsum(sizes)
    sums = np.add.reduceat(np.square(draws), ends - sizes, axis=1)
    return np.median(np.sqrt(sums / sizes), axis=1)


# ── Per-combo RMSE of every method ────────────────────────────────────


def _select(df, context, features, splits):
    df = df[df["context"] == context]
    # avg_model and sample carry features "None" and are copied per context
    df = df[
        df["ref"].isin(["avg_model", "sample"]) | (df["features"] == features)
    ]
    if splits is not None:
        df = df[df["samples"].isin(splits)]
    return df


def combo_rmse(
    by_cl: pd.DataFrame, context: str, features: str, splits=None
) -> pd.DataFrame:
    """Per-combo RMSE as ``aggregate_and_log`` scored it.

    DMM values are medians over random seeds, training-set values also over
    the CV splits that trained on the line. Regressors are scored against
    replicate-averaged, time-harmonised targets here (see
    ``matched_combo_rmse``).
    """
    df = _select(
        by_cl.rename(columns={"sample": "cell_line"}),
        context,
        features,
        splits,
    )
    return (
        df.groupby(["ref", "dataset", *COMBO])["rmse"].median().reset_index()
    )


def matched_combo_rmse(
    traj: pd.DataFrame, context: str, features: str, splits=None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-combo RMSE of every method on the same individual measurements.

    ``evaluate_regressors.py`` scores the regressors against their own
    training targets: replicate means on a gap-filled time grid. At the
    shared 0- and 9-min points they therefore see one averaged value where
    the mechanistic models see two replicates. Here the regressors'
    predictions are scored against the measurement rows the mechanistic
    models are scored on, matched on time point.

    Returns the per-combo RMSE (medians over seeds and splits, as in
    ``combo_rmse``) and, per regressor and dataset, the fraction of
    measurement rows that had a regressor prediction to score.
    """
    df = _select(
        traj.rename(columns={"sample": "cell_line"}), context, features, splits
    )
    keys = ["samples", "dataset", *COMBO, petab.TIME]
    # avg_model has exactly one row per measurement and split
    rows = df.loc[df["ref"] == "avg_model", keys + ["obs"]]

    mech = df.loc[
        df["ref"].isin(MECHANISTIC_REFS), keys + ["ref", "job", "obs", "sim"]
    ]
    reg = df.loc[df["ref"].isin(REGRESSION_MODES), keys + ["ref", "sim"]]
    if reg.duplicated(keys + ["ref"]).any():
        raise ValueError("expected one regressor prediction per time point")
    reg = rows.merge(reg, on=keys, how="left")
    coverage = (
        reg.assign(scored=reg["sim"].notna())
        .groupby(["ref", "dataset"])["scored"]
        .mean()
        .reset_index()
    )

    scored = pd.concat([mech, reg.dropna(subset=["sim"])], ignore_index=True)
    scored["sq"] = np.square(scored["obs"] - scored["sim"])
    # as in aggregate_and_log, failed simulations do not count
    scored = scored[np.isfinite(scored["sq"])]
    per_run = (
        scored.groupby(
            ["ref", "dataset", "samples", "job", *COMBO], dropna=False
        )["sq"]
        .mean()
        .pow(0.5)
        .rename("rmse")
        .reset_index()
    )
    return (
        per_run.groupby(["ref", "dataset", *COMBO])["rmse"]
        .median()
        .reset_index(),
        coverage,
    )


def data_average_combo_rmse(
    traj: pd.DataFrame,
    meas: pd.DataFrame,
    context: str,
    features: str,
    data: str = "dream_cytof",
    splits=None,
) -> pd.DataFrame:
    """Per-combo RMSE of the mean measured trajectory of the training lines.

    For each split, every combo is predicted by the average over that
    split's training lines (replicates averaged within a line first) at the
    same condition, observable and time. This is the data the negative
    control (``avg_model``) is fitted to, so the two agree where the
    mechanistic model structure does not limit the population-average fit.
    Scored on the same measurement rows as ``matched_combo_rmse``, with the
    same median over splits; ``meas`` must hold the training lines of every
    split (``load_scored_measurements``).
    """
    df = _select(
        traj.rename(columns={"sample": "cell_line"}), context, features, splits
    )
    keys = ["samples", "dataset", *COMBO, petab.TIME]
    rows = df.loc[df["ref"] == "avg_model", keys + ["obs"]]
    point = ["condition", "observable", petab.TIME]
    per_line = meas.groupby(["cell_line", *point])[petab.MEASUREMENT].mean()
    preds = []
    for split, split_rows in rows.groupby("samples"):
        lines = training_samples(Wildcards(data, split))
        average = (
            per_line[per_line.index.get_level_values("cell_line").isin(lines)]
            .groupby(point)
            .mean()
            .rename("sim")
        )
        preds.append(
            split_rows.merge(average.reset_index(), on=point, how="left")
        )
    pred = pd.concat(preds, ignore_index=True)
    if pred["sim"].isna().any():
        raise ValueError("time points without training measurements")
    pred["sq"] = np.square(pred["obs"] - pred["sim"])
    return (
        pred.groupby(["dataset", "samples", *COMBO])["sq"]
        .mean()
        .pow(0.5)
        .groupby(["dataset", *COMBO])
        .median()
        .rename("rmse")
        .reset_index()
        .assign(ref=DATA_AVERAGE)[["ref", "dataset", *COMBO, "rmse"]]
    )


# ── Paired tests ──────────────────────────────────────────────────────


def _sign_flip_p(deltas: np.ndarray) -> float:
    """Exact two-sided sign-flip test of mean(deltas) = 0."""
    observed = abs(deltas.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(deltas))))
    return float(
        np.mean(np.abs((flips * deltas).mean(axis=1)) >= observed - 1e-12)
    )


def paired_tests(
    combo: pd.DataFrame,
    dataset: str = "val",
    reference: str = "DMM",
    baselines=BASELINES,
) -> pd.DataFrame:
    """Wilcoxon signed-rank test of the DMM against each baseline.

    Pairs are (cell line x condition x observable) combos with an RMSE for
    both methods. ``delta`` is DMM minus baseline, so negative values favour
    the DMM; ``pct_lower`` compares the median RMSEs (what the boxes in
    Fig. 1C show). Combos of one cell line are not independent, so
    ``p_cell_lines`` repeats the comparison with one mean delta per cell
    line (exact sign-flip test; with five lines its smallest value is
    0.0625).
    """
    wide = combo[combo["dataset"] == dataset].pivot_table(
        index=COMBO, columns="ref", values="rmse"
    )
    rows = []
    for baseline in baselines:
        if baseline not in wide:
            continue
        pair = wide[[reference, baseline]].dropna()
        delta = pair[reference] - pair[baseline]
        test = wilcoxon(pair[reference], pair[baseline])
        per_line = delta.groupby(level="cell_line").mean()
        rows.append(
            {
                "baseline": baseline,
                "n_combos": len(pair),
                "n_cell_lines": len(per_line),
                "median_rmse_dmm": pair[reference].median(),
                "median_rmse_baseline": pair[baseline].median(),
                "median_delta": delta.median(),
                "pct_lower": 100
                * (1 - pair[reference].median() / pair[baseline].median()),
                "median_pct_lower": 100 * (-delta / pair[baseline]).median(),
                "dmm_lower": int((delta < 0).sum()),
                "W": test.statistic,
                "p": test.pvalue,
                "cell_lines_dmm_lower": int((per_line < 0).sum()),
                "p_cell_lines": _sign_flip_p(per_line.to_numpy()),
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    return out


# ── Plotting ──────────────────────────────────────────────────────────

# Boxes in Fig. 1C: (ref, dataset) -> tick label; "val" holds the held-out
# predictions. The elastic net is the paper's linear-regression baseline
# (MODEL_LABELS in figure_config), so it carries that name here too.
PLOT_BOXES = {
    ("DMM", "train"): "DMM\n(train)",
    ("DMM", "val"): "DMM\n(test)",
    ("elasticnet", "val"): "Lin. reg.\n(test)",
}
NOISE_LINE_STYLE = {"color": "#ff7f0e", "linestyle": "--"}


# Box width in category units; the tags of the highlighted combos go just
# right of the DMM test box, clear of the next box
BOX_WIDTH = 0.5


def plot_rmse_by_method(
    ax,
    combo: pd.DataFrame,
    noise: float = None,
    boxes: dict = None,
    highlight: dict = None,
    ymax: float = None,
    seed: int = 0,
):
    """Per-combo RMSE of the DMM against the controls and a regression baseline.

    ``boxes`` maps ``(ref, dataset)`` to a label and is drawn as boxes with the
    combos as points (default ``PLOT_BOXES``). The negative and positive
    controls are horizontal lines at their median RMSE on the test combos and
    ``noise`` is the noise floor, styled like the reference lines of the other
    figures. ``highlight`` maps tags to DMM test combos ``(cell_line,
    condition, observable)``, whose points are marked and tagged. Points above
    ``ymax`` are drawn as triangles in a row above the axis, labeled "> ymax".

    Returns the reference lines, for a legend.
    """
    import seaborn as sns
    from matplotlib import patheffects
    from matplotlib.transforms import ScaledTranslation

    from figures_paper.figure_config import (
        BARPLOT_REF_LINE_COLORS,
        BARPLOT_REF_LINE_STYLES,
        BARPLOT_REF_LINE_WIDTH,
        FONTSIZE,
        LW_THIN,
        REF_DISPLAY_MAP,
        configure_axis_spines,
    )

    boxes = PLOT_BOXES if boxes is None else boxes
    colors = {("DMM", "train"): "#1f77b4", ("DMM", "val"): "#d62728"}
    present = set(zip(combo["ref"], combo["dataset"]))
    keys = [key for key in boxes if key in present]
    rows = {
        key: combo[(combo["ref"] == key[0]) & (combo["dataset"] == key[1])]
        for key in keys
    }
    df = pd.concat([rows[key].assign(method=boxes[key]) for key in keys])
    names = [boxes[key] for key in keys]

    sns.boxplot(
        data=df,
        x="method",
        y="rmse",
        order=names,
        hue="method",
        palette={boxes[key]: colors.get(key, "#bdbdbd") for key in keys},
        legend=False,
        width=BOX_WIDTH,
        linewidth=LW_THIN,
        fliersize=0,
        ax=ax,
    )
    # The combos as points; highlighted ones sit on the box's center line and
    # are tagged to its right
    rng = np.random.default_rng(seed)
    # Points above ymax go in a row 10 pt above the top of the axis
    above_axis = ax.get_xaxis_transform() + ScaledTranslation(
        0, 10 / 72, ax.figure.dpi_scale_trans
    )
    test_x = keys.index(("DMM", "val")) if ("DMM", "val") in keys else None
    marked = pd.MultiIndex.from_tuples(list((highlight or {}).values()))
    above = False
    for x, key in enumerate(keys):
        points = rows[key]
        if x == test_x:
            points = points[~points.set_index(COMBO).index.isin(marked)]
        points = points.assign(x=x + rng.uniform(-0.2, 0.2, len(points)))
        out = points["rmse"] > ymax if ymax is not None else False
        ax.scatter(
            points.loc[~out, "x"],
            points.loc[~out, "rmse"],
            s=1,
            color="#333333",
            alpha=0.5,
            linewidths=0,
            zorder=3,
        )
        if ymax is not None and out.any():
            above = True
            ax.scatter(
                points.loc[out, "x"],
                np.ones(out.sum()),
                transform=above_axis,
                marker="^",
                s=6,
                color="#333333",
                linewidths=0,
                clip_on=False,
                zorder=3,
            )
    if highlight and test_x is not None:
        test = rows[("DMM", "val")].set_index(COMBO)["rmse"]
        for tag, key in highlight.items():
            ax.scatter(
                test_x,
                test[key],
                s=14,
                color="#d62728",
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
            )
            ax.text(
                test_x + BOX_WIDTH / 2 + 0.05,  # just right of the box
                test[key],
                tag,
                ha="left",
                va="center",
                fontsize=FONTSIZE,
                color="#d62728",
                zorder=5,
                path_effects=[
                    patheffects.withStroke(linewidth=2, foreground="white")
                ],
            )

    lines = []
    for ref in ("avg_model", "sample"):
        rmse = combo.loc[
            (combo["ref"] == ref) & (combo["dataset"] == "val"), "rmse"
        ]
        if len(rmse):
            label = REF_DISPLAY_MAP[ref]
            lines.append(
                ax.axhline(
                    rmse.median(),
                    color=BARPLOT_REF_LINE_COLORS[label],
                    linestyle=BARPLOT_REF_LINE_STYLES[label],
                    linewidth=BARPLOT_REF_LINE_WIDTH,
                    label=label,
                    zorder=2.5,
                )
            )
    if noise is not None:
        lines.append(
            ax.axhline(
                noise,
                linewidth=BARPLOT_REF_LINE_WIDTH,
                label="noise floor",
                zorder=2.5,
                **NOISE_LINE_STYLE,
            )
        )
    if ymax is not None:
        ax.set_ylim(top=ymax)
        # Fixed tick format, so the "> ymax" label matches the tick labels
        # whatever spacing the locator picks
        ax.yaxis.set_major_formatter("{x:.2f}")
    if above:
        ax.text(
            -0.03,
            1,
            f"> {ymax:.2f}",
            transform=ax.transAxes
            + ScaledTranslation(0, 10 / 72, ax.figure.dpi_scale_trans),
            ha="right",
            va="center",
            fontsize=FONTSIZE,
        )
    ax.set_xlabel("")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", labelsize=FONTSIZE)
    configure_axis_spines(ax, top=False, right=False, left=True, bottom=True)
    ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)
    ax.grid(False)
    return lines


def main(
    model: str = "EGFR_MAPK__logobs",
    data: str = "dream_cytof",
    context: str = "cytof_init",
    features: str = "RFE_8_permute",
    figure: str = "figure1a",
):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    train_lines = training_samples(Wildcards(data, "all"))
    meas = load_scored_measurements(model, data, train_lines + test_samples)
    pairs = replicate_pairs(meas)
    pairs["cell_lines"] = np.where(
        pairs["cell_line"].isin(test_samples), "test", "train"
    )
    print(
        f"{meas['cell_line'].nunique()} cell lines, {len(meas)} measurements\n"
    )
    for by in (
        None,
        ["pairing"],
        ["cell_lines"],
        ["pairing", "cell_lines"],
        ["pairing", "observable"],
        ["pairing", "condition", "time"],
    ):
        print(noise_floor(pairs, by).round(3).to_string(index=False), "\n")

    outdir = evaluations_dir / model / data
    traj_file = outdir / f"trajectories_{figure}.csv"
    if not traj_file.exists():
        print(f"{traj_file} not found, skipping the paired tests")
        return
    traj = pd.read_csv(traj_file, index_col=0, low_memory=False)
    by_cl = pd.read_csv(outdir / f"by_cl_cond_obs_{figure}.csv", index_col=0)
    for heldout, splits in HELDOUT_SPLITS.items():
        matched, coverage = matched_combo_rmse(traj, context, features, splits)
        print(f"== held-out set: {heldout}\n{coverage.to_string(index=False)}")
        medians = matched.groupby(["ref", "dataset"])["rmse"].agg(
            ["size", "median"]
        )
        print(medians.round(3).to_string())
        heldout = matched.query("ref == 'DMM' and dataset == 'val'")
        floor = combo_noise_floor(
            pairs, meas[meas["cell_line"].isin(heldout["cell_line"])]
        )
        print(
            "noise floor, median per-combo RMSE of a perfect model: "
            f"{np.median(floor):.3f} "
            f"(95% of draws {np.quantile(floor, 0.025):.3f}-"
            f"{np.quantile(floor, 0.975):.3f})"
        )
        for label, combo in (
            ("matched", matched),
            ("as aggregated", combo_rmse(by_cl, context, features, splits)),
        ):
            print(
                f"-- {label}\n",
                paired_tests(combo).round(4).to_string(index=False),
            )
        average = data_average_combo_rmse(
            traj, meas, context, features, data, splits
        )
        with_average = pd.concat([matched, average], ignore_index=True)
        for reference, baseline in (
            (DATA_AVERAGE, "avg_model"),
            ("DMM", DATA_AVERAGE),
        ):
            print(
                f"-- {reference} vs. {baseline} (own test, not in the Holm"
                " family above; '_dmm' columns refer to the first method)\n",
                paired_tests(
                    with_average, reference=reference, baselines=[baseline]
                )
                .round(4)
                .to_string(index=False),
            )


if __name__ == "__main__":
    import fire

    fire.Fire(main)
