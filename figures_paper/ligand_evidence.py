"""Model-independent evidence on growth factor ligand levels (Fig. 5A).

Mechanistic integration of EGFR transcript lowers the held-out error, while
integrating the ERBB ligands does not. The analyses here ask why, without
involving the DMM:

1. Correlation of ligand transcript levels with baseline p-ERBB2 and with the
   EGF-induced responses of the four model observables, computed three ways
   (all cell lines; expressing versus not; within expressing lines only),
   because most ligands sit at the detection floor in a third of the panel.
2. The same correlations partialled on what the baseline model is given: the
   eight ``cytof_init`` features of the encoder plus the mechanistically
   integrated EGFR transcript.
3. The two filters that keep ligands out of every data-driven analysis in the
   paper: the median-expression cutoff of Fig. 3F and the variance cutoff of
   the 501-gene highly-variable set.
4. Whether baseline p-ERBB2 can be predicted out of sample from ligand and
   sheddase expression at all, with measured baseline markers as a reference and
   the Fig. 3F transcript list as a selection-biased upper bound.

Ligand levels are the values mechanistic integration rescales by, read from the
same PEtab tables as ``receptor_evidence``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from receptor_evidence import (  # noqa: E402,F401
    DATA,
    MODEL,
    PERBB2,
    RESPONSE_LABELS,
    baseline_perbb2,
    egf_responses,
    load_petab_tables,
    load_rf_importances,
    panel_factor,
    rf_inputs,
)

from common import evaluations_dir, features_dir  # noqa: E402
from dmm.feature_selection import load_data  # noqa: E402

# Ligands of the ERBB system. The first five are the ones Fig. 5A integrates.
INTEGRATED = ("BTC", "EREG", "NRG1", "NRG2", "TGFA")
EGFR_LIGANDS = ("EGF", "TGFA", "BTC", "EREG", "AREG", "HBEGF", "EPGN")
ERBB34_LIGANDS = ("NRG1", "NRG2", "NRG3", "NRG4")
LIGANDS = EGFR_LIGANDS + ERBB34_LIGANDS
SHEDDASES = ("ADAM10", "ADAM17", "ADAM9", "ADAM12", "BACE1", "BACE2", "MMP9")
# sheddases the proteomics panel also quantifies
PROTEIN_SHEDDASES = ("ADAM10", "ADAM17", "ADAM9", "BACE2")
RECEPTORS = ("EGFR", "ERBB2", "ERBB3", "ERBB4")
# ligand x sheddase terms: ADAM17 for the EGFR ligands it sheds, ADAM10 and
# BACE1 for betacellulin and the neuregulins
PAIRS = (
    ("TGFA", "ADAM17"),
    ("AREG", "ADAM17"),
    ("HBEGF", "ADAM17"),
    ("EREG", "ADAM17"),
    ("BTC", "ADAM10"),
    ("EGF", "ADAM10"),
    ("NRG1", "ADAM10"),
    ("NRG1", "BACE1"),
    ("NRG2", "BACE1"),
)

# log2 CPM of a transcript with no counts: the detection floor of the panel
FLOOR = float(np.log2(0.1))
# Fig. 3F keeps transcripts above this median level before correlating
EXPRESSION_CUTOFF = -2.5
N_HVG = 501  # size of the highly variable set the RFE starts from
# context and feature set the Fig. 4/5 models are trained with
ENCODER_CONTEXT = "cytof_init"
ENCODER_FEATURES = "RFE_8_permute"
FULL_PANEL_FEATURES = "RFE_15_permute"
# the parameter Fig. 3F correlates transcripts with, and the model and figure
# Fig. 3 reads it from (an EGFR-transcript-augmented model, not MODEL)
PERBB2_PARAMETER = "ERBB2_p_Y1248_ERBB2_kw"
FIG3F_MODEL = "EGFR_MAPK__logobs_tegfr_aggavg"
FIG3F_FIGURE = "figure1a"

CACHE_DIR = evaluations_dir / MODEL / DATA / "ligand_evidence"


# ---------------------------------------------------------------------------
# 1. Levels, readouts and the encoder's own inputs
# ---------------------------------------------------------------------------


def transcript_levels(
    tables: dict,
    samples: list[str],
    genes: tuple[str, ...] = LIGANDS,
    modality: str = "transcriptomics",
) -> pd.DataFrame:
    """Gene levels per cell line, replicate mean, no imputation.

    Values are on the scale of the input tables, i.e. what mechanistic
    integration rescales by.
    """
    mt = tables["measurement_table"]
    mt = mt[
        (mt["measurementType"] == modality)
        & mt["FEATURE_ID"].isin(genes)
        & (mt["time"] == 0)
    ]
    levels = mt.pivot_table(
        index="preequilibrationConditionId",
        columns="FEATURE_ID",
        values="measurement",
        aggfunc="mean",
    )
    return levels.reindex(index=samples, columns=list(genes))


def expressed(levels: pd.DataFrame, tol: float = 1e-3) -> pd.DataFrame:
    """True where a transcript is above the detection floor."""
    return levels > FLOOR + tol


def readouts(tables: dict, samples: list[str]) -> pd.DataFrame:
    """Baseline p-ERBB2 and the EGF-induced response of each model observable.

    Baseline p-ERBB2 is blanked where it was KNN-imputed (14 of 63 lines): those
    values are borrowed from neighbouring lines in the other markers, so a
    correlation with them is not evidence about this line. The covariates are
    left imputed, because that is what the model is actually given.
    """
    base = baseline_perbb2(tables, samples)
    out = pd.concat(
        [
            base["baseline pERBB2"].where(base["measured"]),
            egf_responses(tables, samples),
        ],
        axis=1,
    )
    return out[list(RESPONSE_LABELS)]


def _feature_file(
    context: str, features: str, split: str = "all", dataset: str = "train"
) -> Path:
    return (
        features_dir
        / MODEL
        / DATA
        / dataset
        / f"{context}__{split}__{features}.csv"
    )


def encoder_inputs(
    context: str = ENCODER_CONTEXT,
    features: str = ENCODER_FEATURES,
    split: str = "all",
    dataset: str = "train",
) -> pd.DataFrame:
    """The features the DMM encoder is given, as written by ``select_features.py``.

    For the Fig. 4/5 models this is the baseline CyTOF panel reduced to eight
    markers, p-ERBB2 (``p.HER2``) among them.
    """
    return pd.read_csv(
        _feature_file(context, features, split, dataset), index_col=0
    )


def model_covariates(
    tables: dict,
    samples: list[str],
    split: str = "all",
    drop: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Everything the baseline model knows: encoder inputs + integrated EGFR transcript.

    ``drop`` leaves out encoder features by name. Dropping ``p.HER2`` gives the
    covariate set that still asks whether a ligand tracks baseline p-ERBB2,
    rather than partialling that readout on itself.
    """
    inputs = encoder_inputs(split=split).drop(columns=list(drop))
    egfr = transcript_levels(tables, samples, ("EGFR",))
    return pd.concat([inputs, egfr.reindex(inputs.index)], axis=1)


# ---------------------------------------------------------------------------
# 2. Correlations, with and without the model's inputs partialled out
# ---------------------------------------------------------------------------


def partial_r(y: pd.Series, x: pd.Series, covariates=None) -> tuple:
    """Pearson correlation of x and y, optionally given covariates.

    ``x`` may be a 0/1 indicator, giving a (partial) point-biserial correlation.
    Returns (r, p, n).
    """
    if covariates is None:
        d = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
        if len(d) < 4 or d["x"].nunique() < 2:
            return np.nan, np.nan, len(d)
        r, p = stats.pearsonr(d["x"], d["y"])
        return r, p, len(d)
    z = (
        covariates.to_frame()
        if isinstance(covariates, pd.Series)
        else covariates
    )
    d = pd.concat([y.rename("y"), x.rename("x"), z], axis=1).dropna()
    if len(d) < z.shape[1] + 6 or d["x"].nunique() < 2:
        return np.nan, np.nan, len(d)
    design = np.column_stack([np.ones(len(d)), d[z.columns].to_numpy()])

    def resid(v):
        return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]

    rx, ry = resid(d["x"].to_numpy()), resid(d["y"].to_numpy())
    r = float(np.corrcoef(rx, ry)[0, 1])
    dof = len(d) - design.shape[1] - 1
    t = r * np.sqrt(dof / (1 - r**2))
    return r, float(2 * stats.t.sf(abs(t), dof)), len(d)


STATISTICS = {
    "all": "all cell lines",
    "onoff": "expressed vs not",
    "expressing": "expressing lines only",
}


def self_adjusted(
    targets: pd.DataFrame,
    covariates: pd.DataFrame | None,
    threshold: float = 0.95,
) -> set:
    """Readouts a covariate already stands for, which cannot be partialled.

    ``baseline pERBB2`` is the encoder's own ``p.HER2`` feature (r = 0.995), so
    partialling it on the model's inputs removes the association by
    construction rather than testing it.
    """
    if covariates is None:
        return set()
    out = set()
    for readout in targets.columns:
        d = pd.concat([targets[readout], covariates], axis=1).dropna()
        if len(d) > 3:
            r = d.corr().iloc[0, 1:].abs()
            if (r > threshold).any():
                out.add(readout)
    return out


def statistics_table(
    levels: pd.DataFrame,
    targets: pd.DataFrame,
    genes: tuple[str, ...] = INTEGRATED,
    reference: str = "EGFR",
    covariates: pd.DataFrame | None = None,
    min_group: int = 10,
    min_expressing: int = 15,
) -> pd.DataFrame:
    """Each gene against each readout, by all three statistics.

    ``small`` marks cells that carry no information: a group too small to
    interpret, the reference gene when it is itself a covariate, or a readout a
    covariate already stands for (see ``self_adjusted``). ``q`` is the
    Benjamini-Hochberg value over the interpretable cells of one statistic,
    excluding the reference gene. With ``covariates``, the reference gene is
    left out because it is itself among them.
    """
    on = expressed(levels)
    blanked = self_adjusted(targets, covariates)
    rows = []
    for kind in STATISTICS:
        for gene in (reference, *genes):
            for readout in targets.columns:
                y = targets[readout]
                ok = y.notna()
                keep = ok & levels[gene].notna()
                small = False
                if kind == "all":
                    x, mask = levels[gene], keep
                elif kind == "onoff":
                    x, mask = on[gene].astype(float), keep
                    small = (
                        min((on[gene] & ok).sum(), (~on[gene] & ok).sum())
                        < min_group
                    )
                else:
                    x, mask = levels[gene], keep & on[gene]
                    small = (on[gene] & ok).sum() < min_expressing
                blank = covariates is not None and (
                    gene == reference or readout in blanked
                )
                if blank or small:
                    r = p = np.nan
                    n = 0
                    small = True
                else:
                    cov = (
                        None
                        if covariates is None
                        else covariates.reindex(mask[mask].index)
                    )
                    r, p, n = partial_r(y[mask], x[mask], cov)
                rows.append(
                    {
                        "kind": kind,
                        "gene": gene,
                        "readout": readout,
                        "r": r,
                        "p": p,
                        "n": n,
                        "small": small,
                    }
                )
    table = pd.DataFrame(rows)
    for kind in STATISTICS:
        sel = (
            (table["kind"] == kind)
            & (table["gene"] != reference)
            & table["p"].notna()
            & ~table["small"]
        )
        if sel.any():
            table.loc[sel, "q"] = multipletests(
                table.loc[sel, "p"], method="fdr_bh"
            )[1]
    return table


# ---------------------------------------------------------------------------
# 3. The filters that keep ligands out of the data-driven analyses
# ---------------------------------------------------------------------------


def rf_percentiles(
    genes: tuple[str, ...],
    context: str = "transcriptomics",
    candidate_set: str = "hvg",
) -> pd.Series:
    """Median importance percentile of each gene across the CV splits.

    Same definition as ``receptor_evidence.receptor_ranks`` (share of features
    with strictly lower importance, seeds averaged first), but for arbitrary
    genes rather than the three receptors. Genes outside the candidate set of a
    round have no percentile there.
    """
    importances, _ = load_rf_importances(recompute=False)
    rows = []
    for (split, ctx, cand), grp in importances.groupby(
        ["split", "context", "candidate_set"]
    ):
        if ctx != context or cand != candidate_set:
            continue
        imp = grp.groupby("feature")["importance"].mean()
        for gene in genes:
            if gene in imp:
                rows.append(
                    {
                        "split": split,
                        "gene": gene,
                        "percentile": 100 * (imp < imp[gene]).mean(),
                    }
                )
    if not rows:
        return pd.Series(index=list(genes), dtype=float)
    return (
        pd.DataFrame(rows)
        .groupby("gene")["percentile"]
        .median()
        .reindex(list(genes))
    )


def gate_table(
    tables: dict,
    samples: list[str],
    genes: tuple[str, ...] = ("EGFR",) + INTEGRATED,
    split: str = "all",
) -> pd.DataFrame:
    """Median level, variance, HVG membership and random forest percentile."""
    inputs, _ = rf_inputs(tables, split, "transcriptomics")
    variance = inputs.var()
    threshold = float(variance.nlargest(N_HVG).min())
    levels = transcript_levels(tables, samples, genes)
    percentile = rf_percentiles(genes)
    table = pd.DataFrame(
        {
            "median_level": levels.median(),
            "variance": variance.reindex(genes),
            "in_hvg": variance.reindex(genes) >= threshold,
            "rf_percentile": percentile.reindex(genes),
        }
    )
    table.attrs["hvg_threshold"] = threshold
    return table


def fig3f_correlations(
    parameter: str = PERBB2_PARAMETER,
    model: str = FIG3F_MODEL,
    context: str = ENCODER_CONTEXT,
    figure: str = FIG3F_FIGURE,
) -> pd.DataFrame:
    """Fig. 3F's analysis for one parameter, through Fig. 3's own code path.

    ``embeddings.compute_marker_parameter_correlations`` applies the panel's
    median-expression pre-filter and reads the fitted parameter with
    ``load_parameter_data``. It needs the per-seed loadings cache that
    ``figure_3.ipynb`` writes under ``figures_paper/.cache/`` for the same model
    and context, even for a single parameter.

    The ranking is computed on the cell lines the parameters were fitted to, so
    it describes the fit; it does not predict unseen lines.
    """
    from embeddings import compute_marker_parameter_correlations

    try:
        corr = compute_marker_parameter_correlations(
            model=model,
            context=context,
            parameters=[parameter],
            data_type="transcriptomics",
            method="pearson",
            figure=figure,
        )
    except FileNotFoundError as err:  # the loadings cache figure_3 writes
        raise FileNotFoundError(
            f"{err}\n\nRun figures_paper/figure_3.ipynb once for model "
            f"{model}, context {context}: it writes that cache."
        ) from err
    return corr.sort_values(
        "correlation",
        key=lambda s: s.abs(),
        ascending=False,
        ignore_index=True,
    )


def fig3f_transcripts(
    n: int = 20,
    parameter: str = PERBB2_PARAMETER,
    recompute: bool = False,
) -> list[str]:
    """The transcripts Fig. 3F ranks highest for a model parameter.

    Cached. Selected on all cell lines against parameters fitted to them, so
    any prediction built on this list is optimistic by construction.
    """
    cache = CACHE_DIR / "fig3f_correlations.parquet"
    if cache.is_file() and not recompute:
        corr = pd.read_parquet(cache)
    else:
        corr = fig3f_correlations(parameter=parameter)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        corr.to_parquet(cache)
    return list(corr["marker"].head(n))


# ---------------------------------------------------------------------------
# 4. Can baseline p-ERBB2 be predicted from expression at all?
# ---------------------------------------------------------------------------


def _cv_r2(y: np.ndarray, X=None, pool=None, k: int = 20, seeds=None) -> float:
    """Out-of-fold R^2 of ridge regression, averaged over fold assignments.

    ``pool`` selects ``k`` features by correlation inside each training fold,
    so selection never sees the held-out lines.
    """
    scores = []
    for seed in range(5) if seeds is None else seeds:
        pred = np.empty_like(y)
        for train, test in KFold(10, shuffle=True, random_state=seed).split(
            y.reshape(-1, 1)
        ):
            parts_train, parts_test = [], []
            if X is not None:
                parts_train.append(X[train])
                parts_test.append(X[test])
            if pool is not None:
                yc = y[train] - y[train].mean()
                pc = pool[train] - pool[train].mean(0)
                r = (pc * yc[:, None]).sum(0) / (
                    np.sqrt((pc**2).sum(0)) * np.sqrt((yc**2).sum()) + 1e-12
                )
                sel = np.argsort(-np.abs(r))[:k]
                parts_train.append(pool[train][:, sel])
                parts_test.append(pool[test][:, sel])
            model = make_pipeline(
                SimpleImputer(),
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-1, 5, 19)),
            )
            model.fit(np.column_stack(parts_train), y[train])
            pred[test] = model.predict(np.column_stack(parts_test))
        scores.append(
            1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        )
    return float(np.mean(scores))


def _apparent_r2(y: np.ndarray, X=None, pool=None, k: int = 20, **_) -> float:
    """R^2 of the same model fitted and scored on all cell lines.

    The counterpart of ``_cv_r2``: same pipeline, same in-sample feature
    selection when ``pool`` is given, but nothing held out. The gap between the
    two is what a selected predictor set buys in fit and loses out of sample.
    """
    if X is None:
        yc = y - y.mean()
        pc = pool - pool.mean(0)
        r = (pc * yc[:, None]).sum(0) / (
            np.sqrt((pc**2).sum(0)) * np.sqrt((yc**2).sum()) + 1e-12
        )
        X = pool[:, np.argsort(-np.abs(r))[:k]]
    model = make_pipeline(
        SimpleImputer(),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-1, 5, 19)),
    )
    model.fit(X, y)
    pred = model.predict(X)
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _select_in_fold(y: np.ndarray, pool: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` transcripts most correlated with ``y`` in this fold."""
    yc = y - y.mean()
    pc = pool - pool.mean(0)
    r = (pc * yc[:, None]).sum(0) / (
        np.sqrt((pc**2).sum(0)) * np.sqrt((yc**2).sum()) + 1e-12
    )
    return np.argsort(-np.abs(r))[:k]


def _ridge():
    return make_pipeline(
        SimpleImputer(),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-1, 5, 19)),
    )


def _r2(y: np.ndarray, pred: np.ndarray, centre: float) -> float:
    """R^2 against the training mean, so train and held-out use one baseline."""
    return float(1 - ((y - pred) ** 2).sum() / ((y - centre) ** 2).sum())


def _fit_scores(
    y: np.ndarray,
    X=None,
    X_test=None,
    pool=None,
    pool_test=None,
    y_test=None,
    k: int = 20,
) -> tuple[float, float]:
    """R^2 on the lines fitted and on the held-out lines, from one fit."""
    if X is None:
        sel = _select_in_fold(y, pool, k)
        X, X_test = pool[:, sel], pool_test[:, sel]
    model = _ridge()
    model.fit(X, y)
    fit = _r2(y, model.predict(X), y.mean())
    test = (
        _r2(y_test, model.predict(X_test), y.mean())
        if y_test is not None and len(y_test)
        else np.nan
    )
    return fit, test


TARGETS = {
    "raw": "baseline p-ERBB2",
    "erbb2": "p-ERBB2 beyond the panel factor",
    "factor": "the panel-wide factor",
}


def recovery_target(
    tables: dict, samples: list[str], target: str = "raw"
) -> pd.Series:
    """Baseline p-ERBB2, the part of it the panel factor does not explain, or the factor."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {sorted(TARGETS)}")
    cytof, *_ = load_data(
        contextualization=ENCODER_CONTEXT,
        samples=samples,
        features=None,
        **tables,
    )
    y = cytof[PERBB2]
    factor, *_ = panel_factor(tables, samples)
    factor = factor.reindex(y.index)
    if target == "factor":
        # the panel composite, defined for every line: only 1 of its 37 markers
        # is ever imputed, so it is not restricted the way p-ERBB2 is
        return factor
    # the two p-ERBB2 targets keep the measured lines only
    measured = (
        baseline_perbb2(tables, samples)["measured"]
        .reindex(y.index)
        .fillna(False)
    )
    y = y.where(measured)
    if target == "raw":
        return y
    fit = np.polyfit(factor[measured], y[measured], 1)
    return y - np.polyval(fit, factor)


def recovery_sets(
    tables: dict, samples: list[str], target: str = "raw"
) -> tuple:
    """Target and predictor sets for every cell line, with the split marked.

    One preprocessing path for all three numbers the figure reports: the fit on
    the training lines, the cross-validated value within them, and the score on
    the cell lines held out of training. Values come from ``load_data`` over all
    cell lines, so the held-out lines are built exactly like the training ones;
    imputation and scaling are fitted inside the model pipeline. Cell lines
    whose target is missing are dropped, which for the two p-ERBB2 targets means
    the lines whose baseline was KNN-imputed.
    """
    cytof, *_ = load_data(
        contextualization=ENCODER_CONTEXT,
        samples=samples,
        features=None,
        **tables,
    )
    tx_all, *_ = load_data(
        contextualization="transcriptomics",
        samples=samples,
        features=None,
        **tables,
    )
    tx_all = tx_all.dropna(axis=1, how="all")
    train = encoder_inputs().index
    test = encoder_inputs(dataset="val").index.difference(train)

    panel = encoder_inputs(features=FULL_PANEL_FEATURES).columns
    observables = [PERBB2, "p.MEK", "p.ERK", "p.p90RSK"]
    measured = [
        c for c in panel if c not in observables and c in cytof.columns
    ]

    y = recovery_target(tables, samples, target)
    tx = transcript_levels(tables, samples, LIGANDS + SHEDDASES)
    protein = transcript_levels(
        tables, samples, PROTEIN_SHEDDASES, modality="proteomics"
    )
    products = pd.DataFrame(
        {
            f"{a}x{b}": (tx[a] - tx.loc[train, a].mean())
            * (tx[b] - tx.loc[train, b].mean())
            for a, b in PAIRS
        },
        index=tx.index,
    )
    hvg = tx_all.columns[
        tx_all.loc[train].var().rank(ascending=False) <= N_HVG
    ]
    top3f = [g for g in fig3f_transcripts() if g in tx_all.columns]

    # Predictor sets are built on the full training set, so they are identical
    # for all three targets; only the rows that can be fitted differ.
    train = train[y.reindex(train).notna()]
    test = test[y.reindex(test).notna()]

    sets = [
        ("BTC transcript alone", "expression", tx[["BTC"]], None),
        ("ligands (11 tx)", "expression", tx[list(LIGANDS)], None),
        ("sheddases (7 tx)", "expression", tx[list(SHEDDASES)], None),
        ("sheddases (4 protein)", "expression", protein, None),
        (
            "ligands + sheddases",
            "expression",
            tx[list(LIGANDS + SHEDDASES)],
            None,
        ),
        (
            "+ ligand x sheddase",
            "expression",
            pd.concat([tx[list(LIGANDS + SHEDDASES)], products], axis=1),
            None,
        ),
        (f"{N_HVG} HVG", "expression", tx_all[hvg], None),
        (
            f"all {tx_all.shape[1]:,} transcripts",
            "expression",
            tx_all,
            None,
        ),
        ("Fig. 3F top 20, selected here", "selected", tx_all[top3f], None),
        ("top 20 chosen in fold", "expression", None, tx_all[hvg]),
        (
            f"measured baseline markers ({len(measured)})",
            "measured",
            cytof[measured],
            None,
        ),
    ]
    return y, train, test, sets


def recovery_cv(
    tables: dict,
    samples: list[str],
    n_permutations: int = 1000,
    recompute: bool = False,
    seed: int = 0,
    target: str = "raw",
) -> pd.DataFrame:
    """How well each kind of measurement predicts baseline p-ERBB2.

    ``r2_train`` scores the lines the model was fitted to, ``r2`` is out of fold
    within them (with a permutation p-value), and ``r2_test`` scores the cell
    lines held out of training -- only five of them, so that column is a sanity
    check on the cross-validated value, not a precise estimate.
    """
    cache = CACHE_DIR / f"recovery_cv_{target}.parquet"
    if cache.is_file() and not recompute:
        return pd.read_parquet(cache)

    y, train, test, sets = recovery_sets(tables, samples, target=target)
    y_train = y.loc[train].to_numpy()
    y_test = y.loc[test].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for name, kind, X, pool in sets:
        frames = {}
        if X is not None:
            frames["X"] = X.reindex(train).to_numpy(float)
            frames["X_test"] = X.reindex(test).to_numpy(float)
        if pool is not None:
            frames["pool"] = pool.reindex(train).to_numpy(float)
            frames["pool_test"] = pool.reindex(test).to_numpy(float)
        cv_kwargs = {
            k: v for k, v in frames.items() if not k.endswith("_test")
        }
        r2 = _cv_r2(y_train, **cv_kwargs)
        fit, r2_test = _fit_scores(y_train, y_test=y_test, **frames)
        null = [
            _cv_r2(rng.permutation(y_train), seeds=(0,), **cv_kwargs)
            for _ in range(n_permutations)
        ]
        rows.append(
            {
                "set": name,
                "kind": kind,
                "target": target,
                "r2_train": fit,
                "r2": r2,
                "r2_test": r2_test,
                "p": (1 + sum(v >= r2 for v in null)) / (n_permutations + 1),
                "null_95": float(np.percentile(null, 95)),
                "n": len(train),
                "n_test": len(test),
            }
        )
    table = pd.DataFrame(rows)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache)
    return table
