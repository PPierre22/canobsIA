#!/bin/bash
# Maps of phenophases of a whole series of orthomosaics on a GPU cluster (SLURM), without R.
# Pass 1 (GPU, the long one): a job array, each task takes one mosaic out of N (--shard i/N).
# Pass 2 (short): one job after the array, which makes the maps of every date.
# A task that stops is simply submitted again: what is done is skipped.
#
#   J=$(sbatch --parsable --array=0-7 pheno_maps_array.sh cells)
#   sbatch --dependency=afterok:$J pheno_maps_array.sh maps
#
# Adapt the account, partition, GPU request and module / environment lines to the cluster.
#SBATCH --job-name=canobsia_pheno
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=canobsia_pheno_%A_%a.out

STEP=${1:-cells}
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}

# source activate canobsia
# export PYTHONPATH=/path/to/canobsIA/inst/python
export CANOBSIA_WEIGHTS_DIR=/path/weights      # python -m canobsia weights dinov3_vits16 -o /path/weights
export HF_HUB_OFFLINE=1

# mosaiques.txt: one mosaic per line (column path of cia_list_mosaics()), at least 5 dates per site
if [ "$STEP" = "cells" ]; then
  python -m canobsia pheno-maps @/path/mosaiques.txt -o /path/maps --step cells --shard "$I/$N"
else
  python -m canobsia pheno-maps @/path/mosaiques.txt -o /path/maps --step maps \
    --mask /path/mask_river.tif --mask-value 1
fi
