#!/bin/bash
#SBATCH -c 1
#SBATCH -N 1
#SBATCH -t 3-00:00
#SBATCH -p ncpu
#SBATCH --mem=8GB
#SBATCH -o snakelog.out
#SBATCH -e snakelog.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=giacomo.fabrini@crick.ac.uk

ml purge
ml Python/3.11.5-GCCcore-13.2.0

source ./venv/bin/activate

snakemake --unlock
