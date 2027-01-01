# Reproduction notes

## What is preserved

The original notebook is byte-for-byte unchanged. Its `%%writefile ch5_diagnostic.py` cell is the source of `src/ch5_diagnostic.py`; no metric formulas or experimental logic were modified. The original auto-exported `.py` file uses IPython syntax and is retained in `archive/` for provenance, not as the executable entry point.

The recorded extraction settings are in `configs/run_config.json`. The analysis argument record is in `results/results.json` (`args`); the image-caption ordering and caption selections are in `data/items.json`. The archived figures, result JSON and tables have not been regenerated.

## Recorded environment

| Dependency | Recorded version |
|---|---|
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| Transformers | 5.22.1 |

The original notebook also installed Accelerate, bitsandbytes, POT, scikit-learn, Matplotlib and Pillow. NumPy is used directly by the analysis. Other exact versions, Python patch version, GPU/driver details, and model repository revisions were not recorded. The requirement files identify the dependencies and recorded versions where known, but are not a fully resolved lockfile. For the closest replication, use the original recorded CUDA-enabled torch/torchvision builds if available for your environment; install the corresponding compatible GPU wheels before the remaining dependencies. A CPU-only synthetic test does not require model-extraction packages.

## Commands

All commands below are run from the repository root. Use the CPU self-test first:

```bash
python -m pip install -r requirements.txt
python src/ch5_diagnostic.py selftest
python scripts/check_repository.py
```

For the published configuration, inspect the planned commands:

```bash
python scripts/reproduce.py --dry-run
```

Then reproduce both stages, or run them separately:

```bash
python scripts/reproduce.py
# OR:
python scripts/reproduce.py --stage extract
python scripts/reproduce.py --stage analyze
```

The launcher reads the published run configuration and analysis argument record. Results are written to `runs/reproduction/results/`; features and COCO files are written to `runs/reproduction/feats/` and `runs/reproduction/coco/`. Supply a different directory using `--work-dir` for additional runs. The launcher checks the 5,000 generated image-caption items against the archived manifest, comparing image basenames and exact captions in order.

Equivalent individual CLI commands (flags from the original notebook and recorded arguments):

```bash
python src/ch5_diagnostic.py extract \
  --out runs/manual/feats --coco runs/manual/coco \
  --n_train 4000 --n_test 1000 --seed 0 --bs 32 --lm_bs 4 \
  --lm mistralai/Mistral-7B-v0.1 --clip openai/clip-vit-base-patch32
python src/ch5_diagnostic.py analyze \
  --feats runs/manual/feats --out runs/manual/results \
  --seed 0 --ks 10,50,100,500,1000 --draws 5 --n_perm 20 \
  --n_gw 500 --pca_dim 256
```

## Expected outputs and comparison

Extraction generates `resnet.npy`, `clip_img.npy`, `clip_txt.npy`, `mistral_last.npy`, `mistral_mid.npy`, `run_config.json` and `items.json`. Analysis generates `results.json`, `tables.md`, `picture9_cka.png` and `picture10_retrieval.png`. Compare the new result JSON and tables to the preserved files in `results/` rather than overwriting them.

The original study used a deterministic NumPy seed, but differences in dependency versions, data or model revisions, hardware, CUDA kernels, and numerical solvers can lead to differences in output. The published record does not establish bitwise reproducibility. GPU execution and large external downloads are required for a complete rerun; this repository does not bundle cached image files, model weights, or extracted embeddings.

The source is a diagnostic study on a fixed 5,000-pair COCO subset, not a general benchmark for every vision-language model.
