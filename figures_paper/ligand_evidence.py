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
4. Whether basal p-ERBB2 can be predicted out of sample from ligand and
   sheddase expression at all, with measured basal markers as a reference and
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
    rf_inputs,
)

from common import evaluations_dir, features_dir  # noqa: E402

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
    """Baseline p-ERBB2 and the EGF-induced response of each model observable."""
    out = pd.concat(
        [
            baseline_perbb2(tables, samples)[["baseline pERBB2"]],
            egf_responses(tables, samples),
        ],
        axis=1,
    )
    return out[list(RESPONSE_LABELS)]


def _feature_file(context: str, features: str, split: str = "all") -> Path:
    return (
        features_dir
        / MODEL
        / DATA
        / "train"
        / f"{context}__{split}__{features}.csv"
    )


def encoder_inputs(
    context: str = ENCODER_CONTEXT,
    features: str = ENCODER_FEATURES,
    split: str = "all",
) -> pd.DataFrame:
    """The features the DMM encoder is given, as written by ``select_features.py``.

    For the Fig. 4/5 models this is the basal CyTOF panel reduced to eight
    markers, p-ERBB2 (``p.HER2``) among them.
    """
    return pd.read_csv(_feature_file(context, features, split), index_col=0)


def model_covariates(
    tables: dict, samples: list[str], split: str = "all"
) -> pd.DataFrame:
    """Everything the baseline model knows: encoder inputs + integrated EGFR transcript."""
    inputs = encoder_inputs(split=split)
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

    ``small`` marks cells where a group is too small to interpret; ``q`` is the
    Benjamini-Hochberg value over the interpretable cells of one statistic,
    excluding the reference gene. With ``covariates``, the reference gene is
    left out because it is itself among them.
    """
    on = expressed(levels)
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
                blank = covariates is not None and gene == reference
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
# 4. Can basal p-ERBB2 be predicted from expression at all?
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


def recovery_cv(
    tables: dict,
    samples: list[str],
    n_permutations: int = 100,
    recompute: bool = False,
    seed: int = 0,
) -> pd.DataFrame:
    """How well each kind of measurement predicts basal p-ERBB2 out of sample.

    Target and predictors are restricted to the training cell lines, since the
    encoder's feature files are written for them.
    """
    cache = CACHE_DIR / "recovery_cv.parquet"
    if cache.is_file() and not recompute:
        return pd.read_parquet(cache)

    panel = encoder_inputs(features=FULL_PANEL_FEATURES)
    all_tx, _ = rf_inputs(tables, "all", "transcriptomics")
    index = all_tx.index.intersection(panel.index)
    panel, all_tx = panel.loc[index], all_tx.loc[index]
    tx = transcript_levels(tables, samples, LIGANDS + SHEDDASES).loc[index]
    protein = transcript_levels(
        tables, samples, PROTEIN_SHEDDASES, modality="proteomics"
    ).reindex(index)
    y = panel[PERBB2].to_numpy()
    observables = [PERBB2, "p.MEK", "p.ERK", "p.p90RSK"]
    rest = [c for c in panel.columns if c not in observables]
    hvg = all_tx.columns[all_tx.var().rank(ascending=False) <= N_HVG]
    products = pd.DataFrame(
        {
            f"{a}x{b}": (tx[a] - tx[a].mean()) * (tx[b] - tx[b].mean())
            for a, b in PAIRS
        },
        index=index,
    )
    top3f = [g for g in fig3f_transcripts() if g in all_tx.columns]

    sets = [
        (
            "ligands (11 tx)",
            "expression",
            {"X": tx[list(LIGANDS)].to_numpy(float)},
        ),
        (
            "sheddases (7 tx)",
            "expression",
            {"X": tx[list(SHEDDASES)].to_numpy(float)},
        ),
        (
            "sheddases (4 protein)",
            "expression",
            {"X": protein.to_numpy(float)},
        ),
        (
            "ligands + sheddases",
            "expression",
            {"X": tx[list(LIGANDS + SHEDDASES)].to_numpy(float)},
        ),
        (
            "+ ligand x sheddase",
            "expression",
            {
                "X": pd.concat(
                    [tx[list(LIGANDS + SHEDDASES)], products], axis=1
                ).to_numpy(float)
            },
        ),
        (f"{N_HVG} HVG", "expression", {"X": all_tx[hvg].to_numpy(float)}),
        (
            f"all {all_tx.shape[1]:,} transcripts",
            "expression",
            {"X": all_tx.to_numpy(float)},
        ),
        (
            "Fig. 3F top 20, selected here",
            "selected",
            {"X": all_tx[top3f].to_numpy(float)},
        ),
        (
            "top 20 chosen in fold",
            "expression",
            {"X": None, "pool": all_tx[hvg].to_numpy(float)},
        ),
        (
            f"measured basal markers ({len(rest)})",
            "measured",
            {"X": panel[rest].to_numpy(float)},
        ),
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for name, kind, kwargs in sets:
        r2 = _cv_r2(y, **kwargs)
        null = [
            _cv_r2(rng.permutation(y), seeds=(0,), **kwargs)
            for _ in range(n_permutations)
        ]
        rows.append(
            {
                "set": name,
                "kind": kind,
                "r2": r2,
                "p": (1 + sum(v >= r2 for v in null)) / (n_permutations + 1),
                "null_95": float(np.percentile(null, 95)),
                "n": len(index),
            }
        )
    table = pd.DataFrame(rows)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache)
    return table
