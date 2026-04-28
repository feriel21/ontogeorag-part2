#!/bin/bash
#SBATCH --job-name=part2_smoketest
#SBATCH --partition=convergence
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/smoketest_%j.out
#SBATCH --error=logs/smoketest_%j.err

# Submit with: sbatch scripts/submit_smoketest.slurm
#
# This script runs the four steps of the smoke test in sequence.
# Stops on first error. Outputs go to data/smoke_test/.

set -euo pipefail

mkdir -p logs

echo "=== node: $(hostname) ==="
echo "=== gpu : $(nvidia-smi -L) ==="
echo "=== date: $(date) ==="

# Activate the Part II venv (must already exist; see README.md)
source ~/kg_part2/venv/bin/activate

cd ~/ontogeorag-part2

echo
echo "=== Step 0: verify data ==="
python scripts/00_verify_data.py

echo
echo "=== Step 2: extract smoke patches ==="
# If you haven't manually picked patches, copy the curated default first
[ -f configs/smoke_patches.yaml ] || cp configs/smoke_patches_default.yaml configs/smoke_patches.yaml
python scripts/02_extract_smoke_patches.py \
    --config configs/smoke_patches.yaml \
    --output data/smoke_test/patches.npz

echo
echo "=== Step 3: SFM smoke test ==="
python scripts/03_smoke_test_sfm.py \
    --patches data/smoke_test/patches.npz \
    --checkpoint models/sfm_vit_base.pth \
    --backend sfm \
    --output data/smoke_test/result.json

echo
echo "=== Step 4: interpret ==="
python scripts/04_interpret_smoke_test.py data/smoke_test/result.json

echo
echo "=== Done at $(date) ==="
echo "Outputs in data/smoke_test/:"
ls -la data/smoke_test/
