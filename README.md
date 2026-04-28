# OntoGeoRAG Part II — Cluster Bring-up & SFM Smoke Test

This is the **first deliverable** of Part II. Its purpose is narrow on purpose:
prove that the Sheng et al. 2023 Seismic Foundation Model (SFM), used frozen,
produces geologically-meaningful embeddings on the Suriname survey (bmfza4-5).

If this smoke test passes, Part II proceeds to the full pipeline (clustering,
KG-grounded labeling, evaluation) and then to the NSR datasets.
If it fails, we diagnose before doing anything else.

---

## Why Suriname first, not NSR

| Property                  | Suriname (bmfza4-5)            | NSR09 + NSR10              |
|---------------------------|--------------------------------|----------------------------|
| Geology                   | MTD margin (matches KG)        | Rifted margin (off-domain) |
| KG alignment              | Direct                         | Limited                    |
| Size                      | 5 lines, ~300 patches          | 67 lines, ~28k patches     |
| Format                    | IEEE float (simple)            | IBM float (TGS-specific)   |
| Expert review             | Antoine knows this region      | Less prior knowledge       |
| Processing                | Single vintage                 | Two vintages, more variation |

**Logic:** if the SFM cannot separate visually obvious patch types on the
clean, in-domain, small Suriname dataset, it will not work on the harder
NSR datasets either. Run the cheap small experiment first.

---

## What "smoke test pass" means, concretely

We pick ~20 patches by eye from Suriname Inline 2240, covering 4 visually
distinct categories:

1. **Layered shelf**: sub-horizontal continuous reflectors at shallow times.
2. **Chaotic / MTD-candidate**: disrupted internal reflections in the slope/basin zone.
3. **Transparent**: low-amplitude zones (typical of upper MTD facies).
4. **Deep noise**: below 4000 ms where migration noise dominates.

For each category we extract 4-6 patches. We encode all of them with the
frozen SFM, compute the 20×20 cosine similarity matrix, and check:

- Same-category similarity > between-category similarity (block structure visible).
- Deep-noise patches are dissimilar to all signal categories.
- Chaotic and layered are clearly separated.

If yes: pass. Proceed to full pipeline.
If no: do not proceed. Diagnose (preprocessing? checkpoint loading? input format?).

---

## Cluster setup (SLURM `convergence`, A100, user `talbi`)

### One-time setup

```bash
# 1. Clone or transfer this repo to the cluster
ssh talbi@convergence
cd ~
mkdir -p ontogeorag-part2 && cd ontogeorag-part2
# (transfer this folder via scp / rsync)

# 2. Create an isolated venv. DO NOT reuse Part I's venv.
python3 -m venv ~/kg_part2/venv
source ~/kg_part2/venv/bin/activate

# 3. Upgrade pip / install build essentials
pip install --upgrade pip wheel setuptools

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download the SFM checkpoint into models/
mkdir -p models
# Download from https://github.com/shenghanlin/SeismicFoundationModel
# Place file as: models/sfm_vit_base.pth
```

### Per-job (run on a compute node, NOT the login node)

```bash
# Get an interactive node with one A100, 4 CPUs, 32 GB RAM, 2 hours
salloc --partition=convergence --gres=gpu:1 --cpus-per-task=4 \
       --mem=32G --time=02:00:00

# Activate venv inside the allocation
source ~/kg_part2/venv/bin/activate
cd ~/ontogeorag-part2

# Verify GPU is visible
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Workflow (in order — do not skip)

### Step 1: Upload the Suriname data to the cluster

```bash
# From your laptop, transfer the 5 SEG-Y files
scp ~/path/to/bmfza4-5_*.sgy talbi@convergence:~/ontogeorag-part2/data/raw/

# On the cluster, verify
ls -la ~/ontogeorag-part2/data/raw/
```

Expected: 5 files totaling ~75 MB.

### Step 2: Verify the data reads correctly

```bash
python scripts/00_verify_data.py
```

This prints a one-line summary per file. Fails fast if anything is wrong with
the SEG-Y reading. Takes <30 seconds.

### Step 3: Pick the smoke-test patches

Two ways:

**Option A (recommended): visual selection**

```bash
python scripts/01_browse_for_smoke_patches.py \
    --line Inline_2240 \
    --output configs/smoke_patches.yaml
```

Opens the section, displays a grid overlay, lets you note coordinates. The
output is a YAML listing 20 patch coordinates with category labels.

**Option B (preset): use the curated default**

The repo ships with `configs/smoke_patches_default.yaml` containing 20
hand-picked patch coordinates from Inline_2240, validated by visual
inspection. Use this if you want to skip the manual selection step:

```bash
cp configs/smoke_patches_default.yaml configs/smoke_patches.yaml
```

### Step 4: Extract the smoke-test patches

```bash
python scripts/02_extract_smoke_patches.py \
    --config configs/smoke_patches.yaml \
    --output data/smoke_test/patches.npz
```

Reads the YAML, extracts each patch from the corresponding SEG-Y file,
applies the same preprocessing the full pipeline will use (crop to signal
zone, percentile_99 normalization, no AGC), saves a .npz with patches and
metadata. Takes ~1 minute.

### Step 5: Run the SFM smoke test (the actual experiment)

```bash
python scripts/03_smoke_test_sfm.py \
    --patches data/smoke_test/patches.npz \
    --checkpoint models/sfm_vit_base.pth \
    --output data/smoke_test/result.json
```

Encodes patches with the frozen SFM, computes the similarity matrix, writes
two outputs:

- `data/smoke_test/result.json`: numerical results (mean within-category and
  between-category similarities, block-structure score).
- `data/smoke_test/similarity_matrix.png`: visual similarity matrix with
  category boundaries.

Takes ~30 seconds on an A100.

### Step 6: Interpret

```bash
python scripts/04_interpret_smoke_test.py data/smoke_test/result.json
```

Prints a verdict: **PASS / SOFT-PASS / FAIL** plus a one-paragraph diagnosis.
Pass criteria are defined explicitly in the script.

---

## What to do after the smoke test

### If PASS

Proceed to the full pipeline (Phase 2 in the Part II workflow document).
Specifically:
1. Build the full Suriname patch dataset (~300 patches, the existing pipeline).
2. Encode all patches.
3. Cluster, label, evaluate.
4. Then begin the NSR adaptation work.

### If SOFT-PASS

Block structure is visible but weaker than expected. Probable causes:
- Stand-in encoder (ViT-MAE) used instead of real SFM weights.
- Pre-processing not optimal (try alternative normalization).
- Smoke-test patch selection is borderline.

Do one more iteration with a tighter patch selection or the real SFM
checkpoint, then re-evaluate.

### If FAIL

Do not proceed. Investigate in this order:
1. Confirm the SFM checkpoint loaded successfully (`scripts/03_smoke_test_sfm.py`
   logs the number of weights loaded vs missing).
2. Inspect 2-3 patches visually — are they obviously what you labeled them?
3. Try the no-normalization variant (some seismic foundation models prefer raw
   amplitude scales).
4. If still failing, the issue is upstream — discuss with John before proceeding.

---

## Repo layout

```
part2-cluster-bringup/
├── README.md                       this file
├── requirements.txt                pinned dependencies
├── configs/
│   ├── default.yaml                pipeline config (preprocessing, encoder)
│   └── smoke_patches_default.yaml  curated 20 patches from Inline_2240
├── src/
│   ├── seismic_io/                 SEG-Y reader (handles IEEE + IBM float)
│   ├── preprocess/                 patch extraction, normalization
│   ├── encode/                     frozen SFM wrapper
│   └── viz/                        figures
├── scripts/
│   ├── 00_verify_data.py
│   ├── 01_browse_for_smoke_patches.py
│   ├── 02_extract_smoke_patches.py
│   ├── 03_smoke_test_sfm.py
│   └── 04_interpret_smoke_test.py
├── data/
│   ├── raw/                        SEG-Y files (gitignored)
│   ├── patches/                    full patch datasets (later)
│   ├── embeddings/                 SFM embeddings (later)
│   └── smoke_test/                 smoke test outputs
├── models/                         SFM checkpoint (gitignored)
└── notes/                          design notes
```

---

## What this bring-up does NOT do

Deliberately:
- No clustering, no labeling, no full pipeline. That comes after pass.
- No NSR data. That comes after Suriname passes.
- No expert review. That comes after the full pipeline runs.
- No paper figures. That comes much later.

The point is to verify one thing — the SFM works on this domain — using the
smallest experiment that can answer the question.
