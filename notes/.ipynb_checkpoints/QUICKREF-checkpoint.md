# Quick reference

## TL;DR

```bash
# On the cluster, after one-time setup (see README.md):

# Interactive (recommended for first run)
salloc --partition=convergence --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=02:00:00
source ~/kg_part2/venv/bin/activate
cd ~/ontogeorag-part2

python scripts/00_verify_data.py
cp configs/smoke_patches_default.yaml configs/smoke_patches.yaml
python scripts/02_extract_smoke_patches.py --config configs/smoke_patches.yaml --output data/smoke_test/patches.npz
# inspect data/smoke_test/patches_grid.png
python scripts/03_smoke_test_sfm.py --patches data/smoke_test/patches.npz --checkpoint models/sfm_vit_base.pth --output data/smoke_test/result.json
python scripts/04_interpret_smoke_test.py data/smoke_test/result.json

# Or as a batch job
sbatch scripts/submit_smoketest.slurm
```

## Files to inspect after running

| File | What it tells you |
|---|---|
| `data/smoke_test/patches_grid.png` | Are your category labels actually correct? |
| `data/smoke_test/similarity_matrix.png` | Does the SFM separate them? Block-diagonal = yes. |
| `data/smoke_test/result.json` | The numbers behind the verdict. |

## SFM checkpoint

Download from https://github.com/shenghanlin/SeismicFoundationModel.
Place as `models/sfm_vit_base.pth`.

If unavailable, run with `--backend vit_mae` for plumbing-only validation.

## When to use what

- **Curated default** (`configs/smoke_patches_default.yaml`):
  Quick first run. Layered + deep_noise are reliable; chaotic and transparent
  are weaker labels (see disclaimer in the YAML).

- **Custom YAML**: build with `01_browse_for_smoke_patches.py`. Recommended
  before reporting any final number.

## What this does NOT do

- No clustering. Comes after pass.
- No KG labeling. Comes after pass.
- No NSR data. Comes after Suriname passes.
- No paper figures. Much later.
