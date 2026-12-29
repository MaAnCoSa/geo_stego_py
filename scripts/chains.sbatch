#!/bin/bash

#SBATCH --job-name=geostegopy
#SBATCH --account=p046
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-2
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=cpu
#SBATCH --output=slurm-%A_%a.out

SEEDS=(1234 2027 31415)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd "$SLURM_SUBMIT_DIR"

echo "Comienzo del trabajo: $(date)"
echo "Nodos asignados: $SLURM_NODELIST"
echo "Número de nodos: $SLURM_JOB_NUM_NODES"
echo "Número de tareas: $SLURM_NTASKS"

srun bash -c 'echo "Tarea $SLURM_PROCID corriendo en nodo $(hostname)": "$(rocm-smi --showuse)"'

module load python/3.12.3
geo-stego-py --data data/combined_cols.csv --state-noise z=0.3 Y_m1_h=0.3 \
    --pde-sigma f12=2e-5 --infer theta alpha_c alpha_h --train-sampling random \
    --split-seed 1234 --seed "$SEED" --num-burnin 1000 --num-samples 4000 \
    --out-dir "results/chains_${SLURM_ARRAY_JOB_ID}/seed_${SEED}"

echo "El trabajo finalizó: $(date)"
