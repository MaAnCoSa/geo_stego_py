#!/bin/bash
# Submits the three chains (scripts/chains.sbatch) and, once all of them have succeeded,
# geo-stego-chains, which writes diagnostics.csv, traces.png and chains.csv to
# results/chains_<array job id>/. Run it from the repository root.
set -euo pipefail
array_id=$(sbatch --parsable scripts/chains.sbatch)
sbatch --dependency="afterok:${array_id}" --job-name=geo-stego-rhat --time=00:15:00 \
    --cpus-per-task=1 --mem=4G --output="slurm-${array_id}_rhat.out" \
    --wrap "source .venv/bin/activate && geo-stego-chains results/chains_${array_id}/seed_*"
echo "chains: job ${array_id}; outputs in results/chains_${array_id}/"
