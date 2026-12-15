#!/bin/bash
# Features of tree crowns over series of orthomosaics on a GPU cluster (SLURM job array), without R.
# Each task of the array takes one mosaic out of N (--shard i/N); they share the same output folder.
# A task that stops (time limit, node failure) is simply submitted again: what is done is skipped.
#
# Before (on a computer with internet access):
#   python -m canobsia weights dinov2_vits14 dinov3_vits16 -o /path/weights
# Then:  sbatch --array=0-7 extract_array.sh
#
# Adapt the account, partition, GPU request and module / environment lines to the cluster.
#SBATCH --job-name=canobsia_extract
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=canobsia_%A_%a.out

N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}

# conda environment made by cia_setup() / environment.yml, with canobsia on the PYTHONPATH
# source activate canobsia
# export PYTHONPATH=/path/to/canobsIA/inst/python
export CANOBSIA_WEIGHTS_DIR=/path/weights
export HF_HUB_OFFLINE=1

# mosaiques.txt: one mosaic per line (e.g. the column path of cia_list_mosaics()); points.gpkg: cia_sample_pixels()
python -m canobsia extract @/path/mosaiques.txt \
  --crowns /path/points.gpkg --id-col point_id --keep-cols id \
  --cache-dir "${TMPDIR:-/tmp}/canobsia_cache_$I" \
  -o /path/training \
  --backbones dinov2_vits14 dinov3_vits16 \
  --resolution 0.05 --precision fp16 \
  --shard "$I/$N"
