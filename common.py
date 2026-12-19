import os
import re
from collections import namedtuple
from pathlib import Path

import numpy as np

from cytof import get_samples
from dmm.config_options import scan_attributes


# moved from Snakefile
class SafeDict(dict):
    def __missing__(self, key):
        return "{" + key + "}"


# Get the DEBUG environment variable
debug_mode = os.getenv("DEBUG", "false").lower() in ["true", "1", "yes"]

MODEL_FEATURE_PREFIX = "INPUT_"

Wildcards = namedtuple("Wildcards", ["data", "samples"])

basedir: Path = Path(__file__).resolve().parent
fig_dir = basedir / "figures"
evaluations_dir = basedir / "eval"
results_dir = basedir / "res"
data_dir = basedir / "data"
pretrain_dir = basedir / "pretrain"
features_dir = basedir / "features"

PER_SAMPLE_OUTFILE_PARS = str(
    pretrain_dir / "{model}" / "{data}" / "{sample}.csv"
)
PER_SAMPLE_OUTFILE_RESULTS = str(
    pretrain_dir / "{model}" / "{data}" / "{sample}.hdf"
)

FEATURES_OUTFILE = str(
    features_dir
    / "{model}"
    / "{data}"
    / "{dataset}"
    / (
        "__".join(
            {
                x: f"{{{x}}}" for x in ["context", "samples", "features"]
            }.values()
        )
        + ".csv"
    )
)


defaults = {
    x: f"{{{x}}}" for x in scan_attributes if x not in ["model", "data"]
}

tpl_results_file = "__".join(defaults.values())

TRAINED_MODEL = str(
    results_dir / "{model}" / "{data}" / (tpl_results_file + ".eqx")
)


tpl_petab_file = str(data_dir / "{model}__{data}__{file}.tsv")
MEASUREMENTS_FILE = tpl_petab_file.format(
    file="measurements", data="{data}", model="{model}"
)
CONDITIONS_FILE = tpl_petab_file.format(
    file="conditions", data="{data}", model="{model}"
)
OBSERVABLES_FILE = tpl_petab_file.format(
    file="observables", data="{data}", model="{model}"
)

EVALUATION_REFERENCE = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "references"
    / "{samples}_{mode}_{dataset}.csv"
)

# Regressor template and files
tpl_regressor = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "regressors"
    / (
        "__".join(
            f"{{{x}}}"
            for x in [
                "context",
                "samples",
                "mode",
                "features",
            ]
        )
    )
)

EVALUATION_REGRESSOR = tpl_regressor + "__{dataset}.csv"

# using same defaults as above
tpl_evaluation_file = "__".join(defaults.values())

EVALUATION_TRAINING = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "training"
    / "{dataset}"
    / (tpl_evaluation_file + ".csv")
)

EVALUATION_EMBEDDING = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "embeddings"
    / "{dataset}"
    / (tpl_evaluation_file + ".csv")
)

EVALUATION_FULL_PARAMETERS = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "trained_parameters"
    / "{dataset}"
    / (tpl_evaluation_file + ".csv")
)

EVALUATION_PARAMETER_DEVIATIONS = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "trained_param_dev"
    / "{dataset}"
    / (tpl_evaluation_file + ".csv")
)

EVALUATION_SENSITIVITY_PARAMS = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "sensitivity_params"
    / "{dataset}"
    / (tpl_evaluation_file + ".csv")
)

EVALUATION_SENSITIVITY_LATENT = str(
    evaluations_dir
    / "{model}"
    / "{data}"
    / "sensitivity_latent"
    / "{dataset}"
    / (tpl_evaluation_file + ".csv")
)

EVALUATION_PLOT_FILE = "{dataset}__" + tpl_evaluation_file
EVALUATE_ALL_CSVS = str(
    evaluations_dir / "{model}" / "{data}" / "{filename}.csv"
)

test_samples = ["cCAL120", "cCAMA1", "cHCC1143", "cKPL1", "cZR75B"]

# Stratified 10-fold cross-validation over the training cell lines.
#
# The folds are built by walking the cytof_dynamic deviation ranking in serpentine
# order, so each fold spans the whole range of trajectory deviation.  This replaces
# the earlier design, which held out a single cell line per split and picked those
# five lines as the most deviant ones: that selection was unstable (the fifth slot
# was a coin flip under resampling) and the chosen lines were significantly extreme
# in the baseline panel factor (mean |z| 1.29 vs 0.86, p = 0.015), i.e. selected in
# part for measurement gain rather than biology.  Here every training line is
# validated exactly once and no fold is gain-biased (Kruskal-Wallis p = 0.63).
#
# Regenerate with scripts/make_cv_folds.py after any change to the measurements.
CV_FOLDS = {
    "fold0": [
        "cHBL100",
        "cHCC2218",
        "cMACLS2",
        "cUACC3199",
        "cUACC893",
    ],
    "fold1": [
        "cCAL148",
        "cHCC2185",
        "cHCC38",
        "cMFM223",
        "cT47D",
    ],
    "fold2": [
        "cBT474",
        "cMDAMB231",
        "cSKBR3",
        "cUACC812",
        "cZR751",
        "cZR7530",
    ],
    "fold3": [
        "cJIMT1",
        "cLY2",
        "cMCF10A",
        "cMDAMB157",
        "cMDAMB175VII",
        "cOCUBM",
    ],
    "fold4": [
        "c184A1",
        "cBT20",
        "cHCC1395",
        "cHCC1428",
        "cHCC1954",
        "cHCC3153",
    ],
    "fold5": [
        "cAU565",
        "cCAL51",
        "cEFM19",
        "cHCC1569",
        "cHCC1806",
        "cHCC70",
    ],
    "fold6": [
        "cBT483",
        "cDU4475",
        "cEFM192A",
        "cMCF12A",
        "cMCF7",
        "cMDAMB134VI",
    ],
    "fold7": [
        "c184B5",
        "cHCC1500",
        "cHCC1937",
        "cMDAMB453",
        "cMDAMB468",
        "cMX1",
    ],
    "fold8": [
        "cEVSAT",
        "cHCC1419",
        "cHDQP1",
        "cHs578T",
        "cMDAMB361",
        "cMPE600",
    ],
    "fold9": [
        "cBT549",
        "cCAL851",
        "cHCC1187",
        "cHCC202",
        "cMDAMB415",
        "cMDAMB436",
    ],
}


def training_samples(wildcards) -> list[str]:
    samples = get_samples(wildcards.data)
    # filter out samples with missing transcriptomics data
    if "plus_missingtx" not in wildcards.samples:
        missing_transcriptomics = ["cHCC2157", "cMCF10F", "cMDAkb2"]
        samples = [
            sample
            for sample in samples
            if sample not in missing_transcriptomics
        ]
    # filter out test samples
    samples = [sample for sample in samples if sample not in test_samples]
    # filter out validation samples
    samples = [
        sample for sample in samples if sample not in val_samples(wildcards)
    ]
    # subsample if specified
    if m := re.search(r"_(\d+)pct_(\d+)", wildcards.samples):
        n_samples = int(len(samples) * int(m.group(1)) / 100)
        np.random.seed(int(m.group(2)))
        samples = np.random.choice(samples, n_samples, replace=False).tolist()
    return sorted(samples)


def val_samples(wildcards) -> list[str]:
    if wildcards.samples in CV_FOLDS:
        return sorted(CV_FOLDS[wildcards.samples])
    return (
        [f"c{wildcards.samples}"]
        if not wildcards.samples.startswith("all")
        else sorted(test_samples)
    )


def per_sample_pretraining_train(wildcards) -> list[str]:
    return [
        PER_SAMPLE_OUTFILE_PARS.format(
            sample=sample, model=wildcards.model, data=wildcards.data
        )
        for sample in training_samples(wildcards)
    ]


def per_sample_pretraining_test(wildcards) -> list[str]:
    return [
        PER_SAMPLE_OUTFILE_PARS.format(
            sample=sample, model=wildcards.model, data=wildcards.data
        )
        for sample in val_samples(wildcards)
    ]


# Tognetti et al. PAM 50 & luminal/basal, Figure 2, manually extracted
subtypes_tognetti = {
    "c184A1": {"PAM50": "Normal", "Luminal/Basal": "Normal"},
    "cBT20": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cBT474": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cBT549": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cCAL148": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cCAL51": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cCAL851": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cDU4475": {"PAM50": "Other", "Luminal/Basal": "Basal"},
    "cEFM192A": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cEVSAT": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cHBL100": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC1187": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC1395": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC1419": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cHCC1500": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cHCC1569": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC1937": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC1954": {"PAM50": "LB", "Luminal/Basal": "Basal"},
    "cHCC2157": {"PAM50": "Other", "Luminal/Basal": "Basal"},
    "cHCC2185": {"PAM50": "LA", "Luminal/Basal": "Luminal"},
    "cHCC3153": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC38": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC70": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHDQP1": {"PAM50": "Normal", "Luminal/Basal": "Basal"},
    "cJIMT1": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cMCF10A": {"PAM50": "Normal", "Luminal/Basal": "Normal"},
    "cMCF10F": {"PAM50": "Other", "Luminal/Basal": "Normal"},
    "cMCF7": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cMDAMB134VI": {"PAM50": "LA", "Luminal/Basal": "Luminal"},
    "cMDAMB157": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cMDAMB175VII": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cMDAMB361": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cMDAMB415": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cMDAMB453": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cMDAkb2": {"PAM50": "Other", "Luminal/Basal": "Luminal"},
    "cMFM223": {"PAM50": "LA", "Luminal/Basal": "Luminal"},
    "cMPE600": {"PAM50": "LA", "Luminal/Basal": "Luminal"},
    "cMX1": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cOCUBM": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cT47D": {"PAM50": "LA", "Luminal/Basal": "Luminal"},
    "cUACC812": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cUACC893": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cZR7530": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    # added PAM50 and luminal/basal annotations for subchallenge II cell-lines
    "c184B5": {"PAM50": "Normal", "Luminal/Basal": "Normal"},
    "cBT483": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
    "cHCC1428": {"PAM50": "LA", "Luminal/Basal": "Luminal"},
    "cHCC1806": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cHCC202": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cHs578T": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cMCF12A": {"PAM50": "Normal", "Luminal/Basal": "Normal"},
    "cMDAMB231": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cMDAMB468": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cSKBR3": {"PAM50": "HER2", "Luminal/Basal": "Luminal"},
    "cUACC3199": {"PAM50": "Basal", "Luminal/Basal": "Basal"},
    "cZR751": {"PAM50": "LB", "Luminal/Basal": "Luminal"},
}


REGRESSION_MODES = ["linreg", "lasso", "elasticnet"]
