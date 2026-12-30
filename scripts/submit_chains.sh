#!/bin/bash
# Submits the three chains (scripts/chains.sbatch) and, once all of them have succeeded,
# geo-stego-chains, which writes diagnostics.csv, traces.png and chains.csv to
# results/<OUT_PREFIX>_<array job id>/. Run it from the repository root. Its arguments go to
# geo-stego-py, e.g.
#   OUT_PREFIX=pinn_start bash scripts/submit_chains.sh
# (the current setup, each chain started at its PINN; see scripts/chains.sbatch).
# The R-hat job has to be submitted while the chains are queued or running: once they have
# ended, Slurm soon forgets them and refuses the dependency ("Job dependency problem"). Then
# run geo-stego-chains by hand.
set -euo pipefail
prefix=${OUT_PREFIX:-chains}
array_id=$(OUT_PREFIX="$prefix" sbatch --parsable scripts/chains.sbatch "$@")
sbatch --dependency="afterok:${array_id}" --job-name=geo-stego-rhat --account=p046 \
    --partition=cpu --nodes=1 --ntasks=1 --time=00:15:00 --cpus-per-task=1 --mem=4G \
    --output="slurm-${array_id}_rhat.out" \
    --wrap "bash -lc 'module load python/3.12.3 && geo-stego-chains results/${prefix}_${array_id}/seed_*'"
echo "chains: job ${array_id}; outputs in results/${prefix}_${array_id}/"
