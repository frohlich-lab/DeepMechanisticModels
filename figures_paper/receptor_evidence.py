"""Model-independent evidence on receptor levels (Reviewer 2, major point 2).

Two analyses that do not involve the DMM:

1. Correlation of receptor transcript and protein levels (EGFR, ERBB2, ERBB3)
   with CyTOF phospho-ERBB2 (``p.HER2``, Y1248) across cell lines. Baseline
   p-ERBB2 is the EGF-condition t = 0 value, built exactly like the encoder's
   ``cytof_init`` features (replicate mean, KNN-imputed where missing). The
   CyTOF panel has no phospho-EGFR or phospho-ERBB3 channel, so EGF-induced
   responses of the four model observables (maximum over the EGF time course
   minus baseline) are used as context instead.
2. Random-forest importance of receptor levels for the CyTOF dynamics, with
   the estimator, targets and preprocessing of ``select_features.py`` (its
   ``RFE_*``/``HVGRFE_*`` branch). ``select_features.py`` runs ``fire.Fire`` at
   import, so the relevant logic is copied here rather than imported.
3. How far receptor levels survive the pipeline's full RFE, read from the
   feature files of the feature-count scan (Fig. S8).
4. How EGFR transcript relates to all other transcripts: co-expression, and
   whether the transcripts correlated with it share its correlation with
   the EGF-induced responses.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from common import (
    Wildcards,
    evaluations_dir,
    features_dir,
    test_samples,
    training_samples,
)
from cytof import get_samples
from dmm.config_options import Conf
from dmm.feature_selection import load_data
from training_configuration import (
    BEST_FEATURE_SETS,
    CONTEXTS_FEATURES_1C,
    SPLITS_1C,
)
from util import load_petab_base_files

MODEL = "EGFR_MAPK__logobs"
DATA = "dream_cytof"
RECEPTORS = ("EGFR", "ERBB2", "ERBB3")
MODALITIES = ("transcriptomics", "proteomics")
MODALITY_LABELS = {"transcriptomics": "transcript", "proteomics": "protein"}
PERBB2 = "p.HER2"  # CyTOF channel for ERBB2 Y1248, model observable pERBB2

# CV splits of Figure 1 plus the "all" split used for Figures 2-4
SPLITS = ("BT20", "HCC1500", "HCC2185", "MCF7", "UACC3199", "all")
# seed 42 is the one select_features.py uses; the others check stability
SEEDS = (42, 43, 44, 45, 46)
N_JOBS = 3  # shared laptop: never more than 3 workers

RESPONSE_LABELS = {
    "baseline pERBB2": "baseline\np-ERBB2",
    "pERBB2_Y1248_obs": "Δp-ERBB2",
    "pMEK_S222_obs": "Δp-MEK",
    "pERK_Y204_obs": "Δp-ERK",
    "pRPS6KA1_S380_obs": r"Δp-p90$^{\mathregular{rsk}}$",
}

CACHE_DIR = evaluations_dir / MODEL / DATA / "receptor_evidence"


def receptor_label(modality: str, gene: str) -> str:
    return f"{gene} {MODALITY_LABELS[modality]}"


def load_petab_tables(model: str = MODEL, data: str = DATA) -> dict:
    """Measurement and observable tables, as ``select_features.py`` loads them."""
    tables = load_petab_base_files(Conf(model=model, data=data))
    del tables["condition_table"]
    return tables


# ---------------------------------------------------------------------------
# 1. Correlations across cell lines
# ---------------------------------------------------------------------------


def receptor_levels(tables: dict, samples: list[str]) -> pd.DataFrame:
    """Receptor levels per cell line, replicate mean, no imputation.

    Columns are ``(modality, gene)``; values are on the scale of the input
    tables (the same values mechanistic integration rescales by).
    """
    mt = tables["measurement_table"]
    mt = mt[
        mt["measurementType"].isin(MODALITIES)
        & mt["FEATURE_ID"].isin(RECEPTORS)
        & (mt["time"] == 0)
    ]
    levels = mt.pivot_table(
        index="preequilibrationConditionId",
        columns=["measurementType", "FEATURE_ID"],
        values="measurement",
        aggfunc="mean",
    )
    return levels.reindex(
        index=samples,
        columns=pd.MultiIndex.from_product([MODALITIES, RECEPTORS]),
    )


def baseline_perbb2(tables: dict, samples: list[str]) -> pd.DataFrame:
    """Baseline p-ERBB2 as in the encoder's ``cytof_init`` features.

    Returns the KNN-imputed value used by the encoder and whether it was
    measured (``True``) or imputed (``False``) for each cell line.
    """
    imputed, *_ = load_data(
        contextualization="cytof_init",
        samples=samples,
        features=None,
        **tables,
    )
    raw, *_ = load_data(
        contextualization="cytof_init",
        samples=samples,
        features=None,
        impute=False,
        **tables,
    )
    imputed = imputed[PERBB2].reindex(samples)
    raw = raw[PERBB2].reindex(samples)
    measured = raw.notna()
    assert np.allclose(imputed[measured], raw[measured])
    return pd.DataFrame({"baseline pERBB2": imputed, "measured": measured})


def egf_responses(tables: dict, samples: list[str]) -> pd.DataFrame:
    """EGF-induced response per model observable: max over t > 0 minus t = 0.

    Uses the harmonised ``cytof_dynamic`` table (the DMM training targets)
    without imputation, so cell lines lacking a baseline value are NaN.
    """
    dyn, *_ = load_data(
        contextualization="cytof_dynamic",
        samples=samples,
        features=None,
        **tables,
    )
    egf = dyn.xs("EGF", axis=1, level=1)
    return pd.DataFrame(
        {
            obs: egf[obs].drop(columns=0.0).max(axis=1) - egf[obs][0.0]
            for obs in egf.columns.get_level_values(0).unique()
        }
    )


def correlate(x: pd.Series, y: pd.Series) -> dict:
    """Pearson and Spearman correlation on complete pairs."""
    xy = pd.concat([x, y], axis=1).dropna()
    r, p = stats.pearsonr(xy.iloc[:, 0], xy.iloc[:, 1])
    rho, p_rho = stats.spearmanr(xy.iloc[:, 0], xy.iloc[:, 1])
    return {
        "n": len(xy),
        "pearson_r": r,
        "pearson_p": p,
        "spearman_rho": rho,
        "spearman_p": p_rho,
    }


def partial_correlate(x: pd.Series, y: pd.Series, z: pd.Series) -> dict:
    """Pearson and Spearman partial correlation of x and y given z."""

    def _partial(a, b, c):
        design = np.column_stack([np.ones_like(c), c])
        res_a = a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
        res_b = b - design @ np.linalg.lstsq(design, b, rcond=None)[0]
        r = np.corrcoef(res_a, res_b)[0, 1]
        dof = len(a) - 3
        t = r * np.sqrt(dof / (1 - r**2))
        return r, 2 * stats.t.sf(abs(t), dof)

    xyz = pd.concat([x, y, z], axis=1).dropna()
    r, p = _partial(*(xyz.iloc[:, i].to_numpy() for i in range(3)))
    rho, p_rho = _partial(
        *(xyz.iloc[:, i].rank().to_numpy() for i in range(3))
    )
    return {
        "n": len(xyz),
        "pearson_r": r,
        "pearson_p": p,
        "spearman_rho": rho,
        "spearman_p": p_rho,
    }


def panel_factor(tables: dict, samples: list[str]) -> tuple:
    """The per-line factor common to the whole baseline CyTOF panel.

    PC1 of the baseline markers, signed so that it rises with the panel. 97% of
    the 37 markers load with the same sign, so it is a per-line shift common to
    the panel -- additive on the arcsinh scale, and close to the panel's own
    mean (r = 0.96 with the plain mean of the centred markers). The phospho
    markers load about twice as heavily as the structural ones.

    What generates it is not established. Cell size (FCS event length, r = 0.00),
    DNA content (r = -0.12), proliferation (that is PC2, on which Ki-67 and
    cyclin B load below this component's median) and run day (P = 0.42) are all
    ruled out; the measured detector variation that does correlate with it,
    ion-cloud offset and width, accounts for 13% of it. Describe it as the
    panel-wide level and say what it is not -- it is not a growth or staining
    axis in any sense that has been shown here.

    Fitted on the training cell lines only and projected onto the held-out
    five. It is a BASELINE axis and does not reach the dynamics: its one
    apparent link to the perturbation data, the EGF-induced pERK response
    (r = -0.33, p = 0.008), is arithmetic and disappears once that marker's own
    baseline is partialled out (+0.14, p = 0.28). The other three EGF responses
    are n.s. either way. Response is max(t>0) - t(0), so an axis that raises
    baselines mechanically depresses it.

    It accounts for a third of the baseline p-ERBB2 level, which is why the
    correlations here are also reported with it partialled out. Removing it
    raises a correlation with that level whenever the factor is unrelated to the
    predictor, which is arithmetic rather than evidence about the factor.
    """
    from dmm.feature_selection import load_data

    cytof, *_ = load_data(
        contextualization="cytof_init",
        samples=samples,
        features=None,
        **tables,
    )
    X = cytof.dropna(axis=1, how="any")
    # Fit on training cell lines only and PROJECT the held-out ones: fitting the
    # PCA on all 63 would let the five test lines shape an axis that downstream
    # analyses then apply to them. The two versions agree closely here
    # (loadings r = 0.996, factor r = 0.9997, correlations below shift by
    # <= 0.005), so this changes no conclusion -- but the all-63 fit is not a
    # defensible default.
    fit = [s for s in X.index if s not in test_samples]
    mean = X.loc[fit].to_numpy(float).mean(0)
    u, sv, vt = np.linalg.svd(
        X.loc[fit].to_numpy(float) - mean, full_matrices=False
    )
    loadings = pd.Series(vt[0], index=X.columns)
    if loadings.sum() < 0:
        loadings = -loadings
    factor = pd.Series(
        (X.to_numpy(float) - mean) @ loadings.to_numpy(float),
        index=X.index,
        name="panel factor",
    )
    return factor, loadings, float((sv**2 / (sv**2).sum())[0])


def correlation_table(
    levels: pd.DataFrame,
    readouts: pd.DataFrame,
    covariate: pd.Series | None = None,
):
    """Long table of correlations, receptor level x readout.

    With ``covariate``, every cell is a partial correlation given it. Adds
    Benjamini-Hochberg q-values over all pairs in the table.
    """

    def stat(x, y):
        if covariate is None:
            return correlate(x, y)
        return partial_correlate(x, y, covariate.reindex(x.index))

    rows = [
        {
            "modality": modality,
            "gene": gene,
            "receptor": receptor_label(modality, gene),
            "readout": readout,
            **stat(levels[(modality, gene)], readouts[readout]),
        }
        for modality, gene in levels.columns
        for readout in readouts.columns
    ]
    table = pd.DataFrame(rows)
    for method in ("pearson", "spearman"):
        p = table[f"{method}_p"]
        table[f"{method}_q"] = multipletests(p, method="fdr_bh")[1]
    return table


def correlation_summary(tables: dict | None = None) -> dict:
    """All correlation results used by the figure and the revision note."""
    tables = tables or load_petab_tables()
    samples = get_samples(DATA)
    levels = receptor_levels(tables, samples)
    baseline = baseline_perbb2(tables, samples)
    responses = egf_responses(tables, samples)
    # Correlations use measured baselines only. The KNN-imputed values (14 lines,
    # among them the line with the most ERBB2 protein) are borrowed from
    # neighbours in the other markers, not measured, so they would dilute any
    # receptor-to-phospho relation.
    measured_baseline = baseline["baseline pERBB2"].where(baseline["measured"])
    readouts = pd.concat([measured_baseline, responses], axis=1)

    baseline_rows = []
    for subset, mask in (
        ("measured baseline only", baseline["measured"]),
        ("all cell lines, encoder baseline", pd.Series(True, samples)),
        (
            "training cell lines (split 'all')",
            pd.Series([s not in test_samples for s in samples], samples),
        ),
    ):
        for modality, gene in levels.columns:
            baseline_rows.append(
                {
                    "subset": subset,
                    "receptor": receptor_label(modality, gene),
                    **correlate(
                        levels.loc[mask, (modality, gene)],
                        baseline.loc[mask, "baseline pERBB2"],
                    ),
                }
            )

    transcript_vs_protein = pd.DataFrame(
        [
            {
                "gene": gene,
                **correlate(
                    levels[("transcriptomics", gene)],
                    levels[("proteomics", gene)],
                ),
            }
            for gene in RECEPTORS
        ]
    )
    egfr_tx = levels[("transcriptomics", "EGFR")]
    partial_given_egfr_tx = pd.DataFrame(
        [
            {
                "receptor": receptor_label(modality, gene),
                "readout": readout,
                **partial_correlate(
                    levels[(modality, gene)], readouts[readout], egfr_tx
                ),
            }
            for modality, gene in levels.columns
            if (modality, gene) != ("transcriptomics", "EGFR")
            for readout in readouts.columns
        ]
    )
    return {
        "samples": samples,
        "levels": levels,
        "baseline": baseline,
        "readouts": readouts,
        "baseline_correlations": pd.DataFrame(baseline_rows),
        "readout_correlations": correlation_table(levels, readouts),
        "readout_correlations_given_panel_factor": correlation_table(
            levels, readouts, covariate=panel_factor(tables, samples)[0]
        ),
        "panel_factor": panel_factor(tables, samples),
        "transcript_vs_protein": transcript_vs_protein,
        "partial_given_egfr_transcript": partial_given_egfr_tx,
    }


# ---------------------------------------------------------------------------
# 2. Random-forest importance, as in select_features.py
# ---------------------------------------------------------------------------


RECEPTOR_SETS = {
    "EGFR (tx + protein)": [
        ("transcriptomics", "EGFR"),
        ("proteomics", "EGFR"),
    ],
    "ERBB2 (tx + protein)": [
        ("transcriptomics", "ERBB2"),
        ("proteomics", "ERBB2"),
    ],
    "ERBB2 protein": [("proteomics", "ERBB2")],
    "ERBB3 (tx + protein)": [
        ("transcriptomics", "ERBB3"),
        ("proteomics", "ERBB3"),
    ],
}


def _cv_r2(y: np.ndarray, X: np.ndarray, seeds=None) -> float:
    """Out-of-fold R^2 of ridge regression, averaged over fold assignments."""
    scores = []
    for seed in range(5) if seeds is None else seeds:
        pred = np.empty_like(y)
        for train, test in KFold(10, shuffle=True, random_state=seed).split(X):
            model = make_pipeline(
                SimpleImputer(),
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-1, 5, 19)),
            )
            model.fit(X[train], y[train])
            pred[test] = model.predict(X[test])
        scores.append(
            1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        )
    return float(np.mean(scores))


def receptor_level_cv(
    corr: dict, n_permutations: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Out-of-fold R^2 of receptor levels for each readout, with a permutation P.

    Ridge regression, 10-fold cross-validation averaged over five fold
    assignments; the null refits on permuted readouts with one assignment.
    Baseline p-ERBB2 (measured lines only) is scored raw and with the
    panel-wide factor regressed out, so a receptor that tracks only the
    ERBB2-specific part shows up. Missing receptor levels are mean-imputed
    inside each training fold.
    """
    levels, readouts = corr["levels"], corr["readouts"]
    factor = corr["panel_factor"][0].reindex(readouts.index)
    base = readouts["baseline pERBB2"]
    has_base = base.notna()
    fit = np.polyfit(factor[has_base], base[has_base], 1)
    targets = {
        "baseline pERBB2": base,
        "baseline pERBB2 | panel factor": base - np.polyval(fit, factor),
        **{c: readouts[c] for c in readouts.columns if c != "baseline pERBB2"},
    }
    rng = np.random.default_rng(seed)
    rows = []
    for target, y in targets.items():
        ok = y.notna()
        yv = y[ok].to_numpy(float)
        for name, cols in RECEPTOR_SETS.items():
            X = levels.loc[ok, cols].to_numpy(float)
            r2 = _cv_r2(yv, X)
            null = np.array(
                [
                    _cv_r2(rng.permutation(yv), X, seeds=[0])
                    for _ in range(n_permutations)
                ]
            )
            rows.append(
                {
                    "readout": target,
                    "receptor levels": name,
                    "n": int(ok.sum()),
                    "cv_r2": r2,
                    "p": (1 + (null >= r2).sum()) / (1 + n_permutations),
                }
            )
    return pd.DataFrame(rows)


def get_hvg(input_df: pd.DataFrame, top_n: int = 500) -> pd.DataFrame:
    """Copy of ``select_features.get_hvg`` for an integer ``top_n``.

    As fixed in commit 50bd9e1 (no low-mean step, which compared
    floating-point residuals of the mean-centered inputs): keeps the
    ``top_n + 1`` most variable features.
    """
    var_threshold = sorted(np.nanvar(input_df, axis=0), reverse=True)[top_n]
    return input_df.loc[:, np.nanvar(input_df, axis=0) >= var_threshold]


def hvg_diagnostics(input_df: pd.DataFrame, top_n: int = 500) -> pd.DataFrame:
    """Why each receptor did or did not pass ``get_hvg``."""
    var_rank = (
        pd.Series(np.nanvar(input_df, axis=0), index=input_df.columns)
        .rank(ascending=False, method="min")
        .astype(int)
    )
    kept = get_hvg(input_df, top_n).columns
    return pd.DataFrame(
        {
            "variance_rank": var_rank.reindex(RECEPTORS),
            "in_hvg_set": [g in kept for g in RECEPTORS],
        },
        index=pd.Index(RECEPTORS, name="gene"),
    )


def rf_inputs(tables: dict, split: str, context: str):
    """Inputs and targets of the first RFE round for one split.

    Mirrors ``prepare_inputs_for_context`` and ``get_selected_features``:
    candidate features after the missingness filter of ``load_data``,
    KNN-imputed and mean-centered on the training cell lines; targets are
    the KNN-imputed ``cytof_dynamic`` table, centered.
    """
    samples = training_samples(Wildcards(DATA, split))
    output, *_ = load_data(
        contextualization="cytof_dynamic",
        samples=samples,
        features=None,
        **tables,
    )
    output = pd.DataFrame(
        KNNImputer().fit_transform(output),
        index=output.index,
        columns=output.columns,
    )
    inputs, *_ = load_data(
        contextualization=context, samples=samples, features=None, **tables
    )
    inputs = pd.DataFrame(
        KNNImputer().fit_transform(inputs),
        index=inputs.index,
        columns=inputs.columns,
    )
    inputs -= inputs.mean()
    output = output.loc[inputs.index, :]
    inputs = inputs.dropna(axis=1, how="any")
    output -= output.mean(axis=0)
    return inputs, output


def rf_importance(inputs, output, seed: int = 42) -> pd.Series:
    """First-round importance, same estimator and rule as the pipeline.

    Impurity importance above 500 features, permutation importance otherwise.
    """
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "regressor",
                RandomForestRegressor(
                    random_state=seed, max_features=0.8, n_jobs=N_JOBS
                ),
            ),
        ]
    ).fit(inputs, output)
    if inputs.shape[1] > 500:
        importances = pipeline.named_steps["regressor"].feature_importances_
    else:
        importances = permutation_importance(
            pipeline, inputs, output, n_repeats=10, random_state=42
        ).importances_mean
    return pd.Series(importances, index=inputs.columns)


def compute_rf_importances(
    tables: dict | None = None,
    splits=SPLITS,
    candidate_sets=("all", "hvg"),
):
    """Importances for all candidate features, per split/context/set/seed.

    ``candidate_set`` is ``"all"`` (every feature passing the missingness
    filter) or ``"hvg"`` (the pipeline's HVG prefilter, i.e. the first round
    of ``HVGRFE_*``). Both use ``SEEDS``; seed 42 is the pipeline's forest.
    """
    tables = tables or load_petab_tables()
    importances, diagnostics = [], []
    for split in splits:
        for context in MODALITIES:
            inputs, output = rf_inputs(tables, split, context)
            diagnostics.append(
                hvg_diagnostics(inputs)
                .reset_index()
                .assign(
                    passes_missingness_filter=[g in inputs for g in RECEPTORS],
                    split=split,
                    context=context,
                    n_candidates=inputs.shape[1],
                )
            )
            for candidate_set in candidate_sets:
                x = get_hvg(inputs) if candidate_set == "hvg" else inputs
                for seed in SEEDS:
                    print(f"{split} {context} {candidate_set} seed {seed}")
                    importances.append(
                        rf_importance(x, output, seed)
                        .rename("importance")
                        .rename_axis("feature")
                        .reset_index()
                        .assign(
                            split=split,
                            context=context,
                            candidate_set=candidate_set,
                            seed=seed,
                        )
                    )
    return pd.concat(importances, ignore_index=True), pd.concat(
        diagnostics, ignore_index=True
    )


def load_rf_importances(recompute: bool = False, tables: dict | None = None):
    """Cached ``compute_rf_importances`` (parquet under ``eval/``).

    Parquet rather than CSV: ``run_notebooks.py`` redirects ``to_csv``.
    """
    imp_file = CACHE_DIR / "rf_importances.parquet"
    diag_file = CACHE_DIR / "rf_receptor_filters.parquet"
    if recompute or not (imp_file.exists() and diag_file.exists()):
        importances, diagnostics = compute_rf_importances(tables)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        importances.to_parquet(imp_file)
        diagnostics.to_parquet(diag_file)
    return pd.read_parquet(imp_file), pd.read_parquet(diag_file)


def receptor_ranks(importances: pd.DataFrame) -> pd.DataFrame:
    """Rank and percentile of each receptor within its modality.

    Importances are averaged over seeds first. ``rank`` is 1 + the number of
    features with strictly higher importance; ``percentile`` is the share of
    features with strictly lower importance (100 = most important, 0 = tied
    with the least important, e.g. never used for a split).
    """
    rows = []
    for (split, context, candidate_set), grp in importances.groupby(
        ["split", "context", "candidate_set"]
    ):
        imp = grp.groupby("feature")["importance"].mean()
        for gene in RECEPTORS:
            row = {
                "split": split,
                "context": context,
                "candidate_set": candidate_set,
                "gene": gene,
                "receptor": receptor_label(context, gene),
                "n_features": len(imp),
                "n_nonzero": int((imp > 0).sum()),
                "n_seeds": grp["seed"].nunique(),
            }
            if gene in imp:
                value = imp[gene]
                row |= {
                    "importance": value,
                    "rank": int((imp > value).sum() + 1),
                    "percentile": 100 * (imp < value).mean(),
                }
            rows.append(row)
    return pd.DataFrame(rows)


def zero_importance_rates(importances: pd.DataFrame) -> pd.DataFrame:
    """Share of single forests (one split, one seed) giving zero importance.

    Compares each receptor with the average feature of its modality, on the
    full candidate set.
    """
    full = importances[importances["candidate_set"] == "all"]
    rows = []
    for context, grp in full.groupby("context"):
        zero = grp["importance"] == 0
        rows.append(
            {
                "context": context,
                "feature": "all features",
                "zero_rate": zero.mean(),
            }
        )
        for gene in RECEPTORS:
            is_gene = grp["feature"] == gene
            if is_gene.any():
                rows.append(
                    {
                        "context": context,
                        "feature": receptor_label(context, gene),
                        "zero_rate": zero[is_gene].mean(),
                    }
                )
    return pd.DataFrame(rows)


def first_round_status(
    ranks: pd.DataFrame, filters: pd.DataFrame
) -> pd.DataFrame:
    """What happens to each receptor in the pipeline's first RFE round.

    One row per receptor and split: excluded by the missingness filter, by
    the HVG prefilter (not among the 501 most variable candidates), or
    ranked among the HVG candidates (rank out of ``n_features``).
    """
    hvg = ranks[ranks["candidate_set"] == "hvg"].set_index(
        ["split", "context", "gene"]
    )
    rows = []
    for _, f in filters.iterrows():
        key = (f["split"], f["context"], f["gene"])
        if not f["passes_missingness_filter"]:
            status = "excluded: >30% missing"
        elif f["in_hvg_set"]:
            status = "ranked"
        else:
            status = "excluded: not among 501 most variable"
        rows.append(
            {
                "split": f["split"],
                "receptor": receptor_label(f["context"], f["gene"]),
                "status": status,
                "variance_rank": f["variance_rank"],
                "n_candidates": f["n_candidates"],
                "rank": hvg.loc[key, "rank"],
                "n_features": hvg.loc[key, "n_features"],
            }
        )
    return pd.DataFrame(rows)


def pipeline_sizes(context: str, split: str) -> list[int]:
    """``HVGRFE_<N>`` sizes this analysis reads from the pipeline's files.

    CV splits: every size of the Fig. S8 feature-count scan. Split ``all``:
    only the final models' size (``BEST_FEATURE_SETS``). Other files in
    ``features/`` (older sizes, selected before the HVG fix) are ignored.
    """
    if split not in SPLITS_1C:
        return [int(BEST_FEATURE_SETS[context].split("_")[1])]
    return sorted(
        int(features.split("_")[1])
        for ctx, features in CONTEXTS_FEATURES_1C
        if ctx == context and features.startswith("HVGRFE_")
    )


def pipeline_selections(context: str, split: str) -> dict[int, list[str]]:
    """The pipeline's ``HVGRFE_<N>`` selections for ``pipeline_sizes``.

    Read from ``features/<model>/<data>/train`` (untracked pipeline output);
    sizes without a file are left out.
    """
    train_dir = features_dir / MODEL / DATA / "train"
    return {
        size: list(pd.read_csv(path, index_col=0, nrows=0).columns)
        for size in pipeline_sizes(context, split)
        if (
            path := train_dir
            / f"{context}__{split}__HVGRFE_{size}_permute.csv"
        ).exists()
    }


def check_hvg_replication(importances: pd.DataFrame) -> pd.DataFrame:
    """Do the pipeline's selections lie inside our replicated HVG sets?

    Checks the files of ``pipeline_selections`` and reports features outside
    the set. Selections made with the HVG fix (50bd9e1) must all lie inside;
    older selections often do not, but older transcript selections can.
    """
    rows = []
    hvg = importances[importances["candidate_set"] == "hvg"]
    for (split, context), grp in hvg.groupby(["split", "context"]):
        for size, selected in pipeline_selections(context, split).items():
            outside = sorted(set(selected) - set(grp["feature"]))
            rows.append(
                {
                    "file": f"{context}__{split}__HVGRFE_{size}_permute.csv",
                    "n_selected": len(selected),
                    "n_outside_replicated_hvg": len(outside),
                    "receptors_selected": [
                        g for g in RECEPTORS if g in selected
                    ],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Survival through the full RFE (Fig. S8 feature-count scan)
# ---------------------------------------------------------------------------


def rfe_survival(splits: tuple[str, ...] = tuple(sorted(SPLITS_1C))):
    """Smallest selection of the Fig. S8 scan that still contains a receptor.

    Reads the pipeline's ``<context>__<split>__HVGRFE_<N>_permute`` feature
    files (``pipeline_selections``): every size of the scan for the CV
    splits (``figure1c`` workflow), only the final size for split ``all``.
    Only files produced with the HVG fix (50bd9e1) are meaningful.
    ``check_hvg_replication`` is necessary but not sufficient to confirm
    that: older transcript selections often lie inside the fixed HVG set too.

    One row per receptor and split. ``smallest_selection`` is the number of
    features in the smallest scanned selection containing the receptor (NaN
    if none does); ``nested`` checks that every larger selection contains it
    too; ``in_final_size_selection`` refers to the selection with the size of
    ``BEST_FEATURE_SETS`` (the feature sets of the final models). Splits
    without feature files are skipped.
    """
    rows = []
    for context in MODALITIES:
        final_size = int(BEST_FEATURE_SETS[context].split("_")[1])
        for split in splits:
            selections = {
                size: set(sel)
                for size, sel in pipeline_selections(context, split).items()
            }
            if not selections:
                continue
            for gene in RECEPTORS:
                kept = [
                    size for size, sel in selections.items() if gene in sel
                ]
                rows.append(
                    {
                        "split": split,
                        "context": context,
                        "gene": gene,
                        "receptor": receptor_label(context, gene),
                        "n_sizes_found": len(selections),
                        "smallest_selection": min(
                            (len(selections[size]) for size in kept),
                            default=np.nan,
                        ),
                        "nested": all(
                            gene in sel
                            for size, sel in selections.items()
                            if kept and size >= min(kept)
                        ),
                        "final_size": final_size,
                        "in_final_size_selection": gene
                        in selections.get(final_size, set()),
                    }
                )
    return pd.DataFrame(rows)


def rfe_path(
    inputs: pd.DataFrame, output: pd.DataFrame, sizes
) -> dict[int, list[str]]:
    """Selections of the pipeline's ``HVGRFE_<N>_permute`` RFE for each N.

    Copies the ``RFE_*``/``HVGRFE_*`` loop of ``select_features.py``
    (reduce factor 0.8, impurity importance above 500 features, permutation
    importance otherwise, columns reordered by importance after each step;
    final selection: top N by permutation importance). Runs with different
    N follow the same elimination path, since the forest seed is fixed, so
    one pass covers all sizes. ``inputs`` are the HVG candidates.

    Inside the pipeline's container (scikit-learn 1.7.1, x86_64) this
    reproduces all 130 Fig. S8 CV-split selections (sizes 4-256) exactly,
    including their order. Outside it the forests, and with them the
    selections, differ: with scikit-learn 1.8.0 on arm64, 7 of 130 came out
    identical (median overlap 75 %).
    """
    reduce_factor = 0.8
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "regressor",
                RandomForestRegressor(
                    random_state=42, max_features=reduce_factor
                ),
            ),
        ]
    )
    x = inputs
    remaining = sorted(sizes, reverse=True)
    selections = {}
    while remaining:
        pipeline.fit(x, output)
        # sizes whose elimination loop stops at the current stage
        stop_here = [n for n in remaining if x.shape[1] * reduce_factor <= n]
        perm = None
        if stop_here or x.shape[1] <= 500:
            perm = permutation_importance(
                pipeline, x, output, n_repeats=10, random_state=42
            ).importances_mean
        for n in stop_here:
            selections[n] = list(x.columns[np.argsort(perm)[::-1][:n]])
            remaining.remove(n)
        if not remaining:
            break
        importances = (
            pipeline.named_steps["regressor"].feature_importances_
            if x.shape[1] > 500
            else perm
        )
        n_target = int(np.ceil(len(importances) * reduce_factor))
        if n_target == x.shape[1]:
            n_target -= 1  # reduce by at least one feature
        x = x.iloc[:, np.argsort(importances)[::-1][:n_target]]
    return selections


# ---------------------------------------------------------------------------
# 4. EGFR transcript among all transcripts
# ---------------------------------------------------------------------------


def _corr_matrix(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """Pearson r between the columns of ``x`` and ``y`` (complete data)."""
    zx = ((x - x.mean()) / x.std()).to_numpy()
    zy = ((y - y.mean()) / y.std()).to_numpy()
    return pd.DataFrame(
        zx.T @ zy / (len(x) - 1), index=x.columns, columns=y.columns
    )


def coexpression_summary(
    tables: dict | None = None, threshold: float = 0.5
) -> dict:
    """EGFR transcript among all transcripts, across cell lines.

    Transcripts are those passing the ``load_data`` missingness filter
    (the RF candidates), all 63 cell lines, constant ones dropped.

    - ``gene_correlations``: per transcript, Pearson r with EGFR transcript
      and with each EGF-induced response (``egf_responses``; pairwise
      complete: n = 49 for ΔpERBB2, whose baseline is missing in 14 lines,
      and 63 for the others).
    - ``partners``: per receptor transcript, the number of other
      transcripts with |r| >= ``threshold`` and the percentage of all
      transcripts that have fewer.
    - ``axis_agreement``: per response, Pearson r across transcripts between
      r(transcript, EGFR transcript) and r(transcript, response).
    - ``egfr_rank``: rank of EGFR transcript among all transcripts by |r|
      (1 = highest), for each EGF-induced response and for each RF target of
      split ``all`` (centered ``cytof_dynamic`` columns, training lines).
    """
    tables = tables or load_petab_tables()
    samples = get_samples(DATA)
    tx, *_ = load_data(
        contextualization="transcriptomics",
        samples=samples,
        features=None,
        **tables,
    )
    tx = tx.loc[:, tx.std() > 0]
    responses = egf_responses(tables, samples)
    gene_corr = pd.concat(
        [tx.corrwith(tx["EGFR"]).rename("EGFR transcript")]
        + [tx.corrwith(responses[obs]).rename(obs) for obs in responses],
        axis=1,
    )

    counts = []
    for start in range(0, tx.shape[1], 2000):
        block = _corr_matrix(tx.iloc[:, start : start + 2000], tx)
        counts.append((block.abs() >= threshold).sum(axis=1) - 1)
    counts = pd.concat(counts)
    partners = pd.DataFrame(
        {
            "n_partners": counts.reindex(RECEPTORS),
            "percentile": [
                100 * (counts < counts[g]).mean() for g in RECEPTORS
            ],
            "median_all_transcripts": counts.median(),
        }
    )

    others = gene_corr.drop(index="EGFR")
    axis_agreement = pd.Series(
        {
            obs: np.corrcoef(others["EGFR transcript"], others[obs])[0, 1]
            for obs in responses
        },
        name="r_across_transcripts",
    )

    inputs, output = rf_inputs(tables, "all", "transcriptomics")
    rf_corr = _corr_matrix(inputs.loc[:, inputs.std() > 0], output)
    ranks = [
        {
            "target_set": "EGF-induced response",
            "target": obs,
            "egfr_r": gene_corr.loc["EGFR", obs],
            "rank": int(
                (gene_corr[obs].abs() >= abs(gene_corr.loc["EGFR", obs])).sum()
            ),
            "n_transcripts": int(gene_corr[obs].notna().sum()),
        }
        for obs in responses
    ] + [
        {
            "target_set": "RF target (split all)",
            "target": target,
            "egfr_r": rf_corr.loc["EGFR", target],
            "rank": int(
                (
                    rf_corr[target].abs() >= abs(rf_corr.loc["EGFR", target])
                ).sum()
            ),
            "n_transcripts": len(rf_corr),
        }
        for target in rf_corr.columns
    ]
    return {
        "gene_correlations": gene_corr,
        "partners": partners,
        "axis_agreement": axis_agreement,
        "egfr_rank": pd.DataFrame(ranks),
    }


RESPONSE_TARGETS = ("pMEK_S222_obs", "pERK_Y204_obs", "pRPS6KA1_S380_obs")


def load_response_target_importances(
    recompute: bool = False, tables: dict | None = None, split: str = "all"
) -> pd.DataFrame:
    """Transcript importances when the RF is fitted to EGF-induced responses.

    Same estimator, inputs and seeds as ``compute_rf_importances`` for
    transcripts, but the targets are the centered EGF-induced responses of
    the three downstream observables (``RESPONSE_TARGETS``; ΔpERBB2 is
    missing in 14 lines). Cached as parquet like the other importances.
    """
    cache = CACHE_DIR / f"rf_response_importances_{split}.parquet"
    if recompute or not cache.exists():
        tables = tables or load_petab_tables()
        inputs, _ = rf_inputs(tables, split, "transcriptomics")
        targets = egf_responses(tables, get_samples(DATA)).loc[
            inputs.index, list(RESPONSE_TARGETS)
        ]
        targets -= targets.mean()
        rows = []
        for candidate_set in ("all", "hvg"):
            x = get_hvg(inputs) if candidate_set == "hvg" else inputs
            for seed in SEEDS:
                rows.append(
                    rf_importance(x, targets, seed)
                    .rename("importance")
                    .rename_axis("feature")
                    .reset_index()
                    .assign(
                        split=split,
                        context="transcriptomics",
                        candidate_set=candidate_set,
                        seed=seed,
                    )
                )
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat(rows, ignore_index=True).to_parquet(cache)
    return pd.read_parquet(cache)


def selected_transcripts(
    size: int | None = None, splits: tuple[str, ...] = tuple(sorted(SPLITS_1C))
) -> dict[str, list[str]]:
    """Transcripts in the pipeline's ``HVGRFE_<size>`` selections, per split.

    Default size: the final models' (``BEST_FEATURE_SETS``). Reads the
    files of ``pipeline_selections``; splits without one are left out.
    """
    size = size or int(BEST_FEATURE_SETS["transcriptomics"].split("_")[1])
    return {
        split: selections[size]
        for split in splits
        if size
        in (selections := pipeline_selections("transcriptomics", split))
    }
