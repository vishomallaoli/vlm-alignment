# Cross-Modal Alignment in Vision-Language Models

**A Survey and Diagnostic Study** · Visho Malla Oli · Sally McDonnell Barksdale Honors College · University of Mississippi · December 2026

Can independently trained vision and language encoders share meaningful representations without being trained together? Motivated by the Neural BUS capstone project, this thesis examines that question through a survey of cross-modal alignment and a controlled diagnostic study comparing pretrained image and caption embeddings.

[**Read the thesis (PDF, eGrove edition)**](thesis/thesis.pdf) · [Defense slides (PDF)](thesis/defense-slides.pdf) · [Research results](results/tables.md) · [Reproduce the study](#reproduce)

## Research at a glance

The literature survey organizes multimodal interfaces into direct projection, learned-query resampling, shared contrastive spaces, and discrete text-mediated protocols. It compares information bottlenecks, token costs, supervision and modularity.

The experiments use 5,000 COCO val2017 image-caption pairs, with 4,000 training pairs and 1,000 held-out pairs. ResNet-50 represents images, Mistral-7B represents captions, and CLIP provides a jointly trained reference. The pipeline measures centered kernel alignment (CKA), orthogonal Procrustes residuals and Gromov-Wasserstein distances, then tests whether paired anchors can improve image-to-caption retrieval.

| Finding | Result |
|---|---:|
| ResNet-50 ↔ Mistral-7B (last layer), paired linear CKA | 0.312 |
| Same features, shuffled pairing CKA | 0.014 |
| Zero-shot PCA-aligned retrieval, Recall@10 | 0.9% |
| Ridge mapping using 100 paired training anchors, Recall@10 | 21.5% |
| Ridge mapping using all 4,000 training anchors, Recall@10 | 44.0% |
| Procrustes mapping using all 4,000 training anchors, Recall@10 | 54.5% |
| Jointly trained CLIP reference, Recall@10 | 88.9% |

**Interpretation:** Although paired representations exhibit greater CKA than shuffled pairs, this does not imply direct zero-shot retrieval compatibility. The observed CKA is also below the analytic isotropic-Gaussian null (0.362); geometric similarity must be interpreted in context. Anchor-based alignment markedly improves retrieval on the held-out set, but remains below the jointly trained CLIP reference. These diagnostics support explicit calibration, not a general claim about multimodal generation or visual question answering. Full-training-set preprocessing limits data-efficiency claims.

## Results

### Representation alignment

![Chapter 5 CKA comparison](results/figures/picture9_cka.png)

*Linear CKA comparing paired representations and shuffled controls. See [Table 5.1](results/tables.md) for additional metrics and the analytic null.*

### Image-to-caption retrieval

![Recall by number of paired anchors](results/figures/picture10_retrieval.png)

*Recall versus the number of paired anchors; evaluations use 1,000 held-out image-caption pairs with 1,000 candidate captions per query. See [Table 5.2](results/tables.md) for complete scores.*

The archived [machine-readable results](results/results.json), [tables](results/tables.md), and original figures are retained unchanged. They are outputs from the reported experiment, not newly generated measurements.

## Reproduce

### 1. Check the analysis pipeline (CPU)

With Python 3 and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/ch5_diagnostic.py selftest
python scripts/check_repository.py
```

The synthetic self-test checks CKA invariance, the analytic null, Procrustes, optimal transport, ridge regression, retrieval and end-to-end analysis. It does not download COCO or model weights.

### 2. Run the diagnostic study (GPU)

Use a compatible NVIDIA CUDA environment or a GPU-backed Google Colab runtime (T4 or better, as recommended in the original notebook). Install the additional extraction dependencies:

```bash
python -m pip install -r requirements-gpu.txt
python scripts/reproduce.py --dry-run
python scripts/reproduce.py
```

This reads the recorded extraction configuration and analysis arguments, downloads COCO val2017 and pretrained model weights, generates embeddings, validates the recorded image-caption manifest, and recreates tables and figures under `runs/reproduction/`. It never writes into the archived `results/` directory. Allow sufficient time and disk space for downloads, model inference and numerical analysis. The original [Colab notebook](notebooks/ch5_diagnostic_colab.ipynb) also contains its self-contained workflow.

See [reproduction notes](docs/reproducibility.md) for environment versions, stage-by-stage commands, expected outputs and limitations.

## Repository layout

| Path | Contents |
|---|---|
| [`thesis/`](thesis/) | Institutional thesis PDF, defense slides and citation information |
| [`src/`](src/ch5_diagnostic.py) | Standalone Python diagnostic CLI extracted from the notebook |
| [`notebooks/`](notebooks/ch5_diagnostic_colab.ipynb) | Original self-contained Colab experiment |
| [`configs/`](configs/run_config.json) | Recorded run configuration and library versions |
| [`data/`](data/items.json) | Exact image-caption manifest (5,000 entries; not the images) |
| [`results/`](results/) | Preserved experiment outputs, figures and tables |
| [`scripts/`](scripts/) | Reproduction launcher and repository integrity checks |
| [`archive/`](archive/) | Original Colab Python export, retained for provenance |

## Citation

Visho Malla Oli. *Cross Modal Alignment in Vision-Language Models: A Survey and Diagnostic Study*. Honors thesis, University of Mississippi, December 11, 2026. [eGrove Honors Theses collection](https://egrove.olemiss.edu/hon_thesis).

The repository includes an [MIT license](LICENSE) for its original code. The thesis PDF carries its original copyright notice and is not relicensed by the code license. External datasets and pretrained models are governed by their respective terms; their files and weights are not redistributed here.
