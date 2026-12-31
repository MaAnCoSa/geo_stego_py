#!/bin/bash
# Eight HMC chains of the current setup (scalar constants, weekly z and Y_m1_h, windowed
# adaptation), one per array task, all on the same random split (--split-seed 1234) and
# each with its own seed. Each task first trains the deterministic PINN with its seed and
# starts its chain at the PINN's weights (--init-weights); PINN_START=0 skips that and
# starts at all-zero weights, as the runs up to job 2304137 did. PDE_SIGMA (default
# "f12=2e-5") gives the --pde-sigma pairs to both the PINN and the chain, e.g.
#   PDE_SIGMA="f12=2e-5 f10=2e-5" OUT_PREFIX=f10_strict bash scripts/submit_chains.sh
# geo-stego-py options given after the script name are added to (or, for options already
# below, replace) the HMC ones below, and OUT_PREFIX (default "chains") names the folder:
#   OUT_PREFIX=pinn_start sbatch scripts/chains.sbatch --num-samples 2000
# writes the PINN to results/pinn_start_<array job id>/pinn_seed_<seed>/ and the chain to
# results/pinn_start_<array job id>/seed_<seed>/. scripts/submit_chains.sh submits this and
# the R-hat over the chains.

#SBATCH --job-name=geostegopy
#SBATCH --account=p046
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-7
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=cpu
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail

# The first three are the seeds of the three-chain jobs up to 2307610.
SEEDS=(1234 2027 31415 4242 777 9001 2718 1618)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
OUT="results/${OUT_PREFIX:-chains}_${SLURM_ARRAY_JOB_ID}"

cd "$SLURM_SUBMIT_DIR"

echo "Comienzo del trabajo: $(date)"
echo "Nodos asignados: $SLURM_NODELIST"
echo "Número de nodos: $SLURM_JOB_NUM_NODES"
echo "Número de tareas: $SLURM_NTASKS"

srun bash -c 'echo "Tarea $SLURM_PROCID corriendo en nodo $(hostname)": "$(rocm-smi --showuse)"'

module load python/3.12.3

# The model and data settings, shared by the PINN and the chain.
read -ra PDE_SIGMAS <<< "${PDE_SIGMA:-f12=2e-5}"
SETUP=(--data data/combined_cols.csv --state-noise z=0.3 Y_m1_h=0.3 --pde-sigma "${PDE_SIGMAS[@]}"
       --infer theta alpha_c alpha_h --weekly-states z Y_m1_h --train-sampling random
       --split-seed 1234 --seed "$SEED")

START=()
if [ "${PINN_START:-1}" != 0 ]; then
    geo-stego-py "${SETUP[@]}" --method pinn --num-iterations 50000 --learning-rate 0.01 \
        --out-dir "$OUT/pinn_seed_${SEED}"
    START=(--init-weights "$OUT/pinn_seed_${SEED}/weights.npz")
fi

geo-stego-py "${SETUP[@]}" --hmc-adaptation windowed --num-burnin 10000 --num-samples 4000 \
    ${START[@]+"${START[@]}"} --out-dir "$OUT/seed_${SEED}" "$@"

echo "El trabajo finalizó: $(date)"
