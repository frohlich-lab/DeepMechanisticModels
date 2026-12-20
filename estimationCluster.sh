#!/bin/bash
#SBATCH -c 1
#SBATCH -N 1
#SBATCH -t 2-00:00
#SBATCH -p ncpu
#SBATCH --mem=8GB
#SBATCH -o snakelog.out
#SBATCH -e snakelog.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=fabian.frohlich@crick.ac.uk

# The venv holds the Snakemake 9 controller and is built against this Python.
# Jobs run in the conda env envs/dmm.yaml, which Snakemake builds once into a
# shared prefix (DMM_SNAKEMAKE_SHARED) and reuses from every checkout; it needs
# conda >= 24.7.1, hence the Anaconda module.  A `conda init` block in ~/.bashrc
# defines a `conda` shell function for an older install, which would shadow it.
ml purge
ml Python/3.11.5-GCCcore-13.2.0
ml Anaconda3/2024.10-1
unset -f conda 2>/dev/null || true

source ./venv/bin/activate

export SLURM_MPI_TYPE=none
export WANDB_MODE=online

# conda and pip cache into the home directory by default, whose 5 GB quota they
# exhaust; keep them next to the shared env prefix.
SHARED=${DMM_SNAKEMAKE_SHARED:-/nemo/lab/froehlichf/home/shared/DeepMechanisticModels/.snakemake}
export CONDA_CHANNEL_PRIORITY=strict
export CONDA_PKGS_DIRS=$SHARED/conda-pkgs PIP_CACHE_DIR=$SHARED/pip-cache XDG_CACHE_HOME=$SHARED/xdg-cache

# Target and extra snakemake options come from the command line, e.g.
#   sbatch estimationCluster.sh                                  # train_and_evaluate
#   sbatch estimationCluster.sh train_and_evaluate --config figure=figure2
#   sbatch estimationCluster.sh paper_results                    # all paper figures
TARGET=${1:-train_and_evaluate}
shift $(( $# > 0 ))

snakemake --unlock
snakemake "$TARGET" --local-cores 1 -j 400 --config num_starts=5 \
    --executor slurm --software-deployment-method conda --conda-prefix "$SHARED/conda" \
    --default-resources slurm_account=froehlichf slurm_partition=ncpu \
    --rerun-incomplete "$@"
