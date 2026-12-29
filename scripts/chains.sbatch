#!/bin/bash
# Three HMC chains of the best setup (job 2281742), one per array task, all on the same
# random split (--split-seed 1234) and each with its own HMC seed. Submit from the
# repository root with scripts/submit_chains.sh, which also queues the R-hat over the chains.
#SBATCH --job-name=geo-stego-chains
#SBATCH --array=0-2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm-%A_%a.out

SEEDS=(1234 2027 31415)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
geo-stego-py --data data/combined_cols.csv --state-noise z=0.3 Y_m1_h=0.3 \
    --pde-sigma f12=2e-5 --infer theta alpha_c alpha_h --train-sampling random \
    --split-seed 1234 --seed "$SEED" --num-burnin 1000 --num-samples 4000 \
    --out-dir "results/chains_${SLURM_ARRAY_JOB_ID}/seed_${SEED}"
