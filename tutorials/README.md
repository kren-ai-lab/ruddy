# Ruddy tutorials

These three guided notebooks use the same antibacterial peptide (ABP) dataset to explore numerical representations with Ruddy. Follow them in order, or open any notebook independently. Ruddy analyzes features; Roxy calculates classical descriptors and Sylphy calculates protein language model embeddings.

| Notebook | Focus | Additional dependency |
| --- | --- | --- |
| [01 — Descriptor EDA](01_descriptor_eda_restructured.ipynb) | Roxy descriptors, quality, group summaries, effects, correlations, length adjustment | Roxy |
| [02 — Embedding space](02_embedding_space_analysis.ipynb) | Real ESM2 embeddings, PCA, UMAP, t-SNE, PERMANOVA, PERMDISP | Sylphy, PyTorch, `ruddy[manifold]` |
| [03 — Feature engineering](03_descriptor_feature_engineering.ipynb) | Quality, relevance, redundancy, VIF, selection decisions | Roxy |

These are guided Jupyter notebooks. The existing [examples](../examples/README.md) are separate standalone workflows.

## Run with uv

From a Ruddy checkout, the `tutorials` dependency group installs every notebook dependency (Roxy, Sylphy, PyTorch, Transformers, plotting and Jupyter tools):

```bash
uv sync --group tutorials --all-extras
uv run jupyter lab tutorials/
# or execute all notebooks headlessly, as CI does (CPU embedding in notebook 02 exceeds the 300 s default cell timeout):
uv run pytest --nbmake --nbmake-timeout=3000 tutorials/
```

The notebooks are committed with their outputs. The [tutorials workflow](../.github/workflows/tutorials.yml) executes them on every relevant change.

## Install manually

Ruddy supports Python 3.11–3.14. For all three notebooks use Python 3.11 or 3.12, because Sylphy requires Python <3.13. From the Ruddy checkout, create and activate an environment, then install Ruddy and the shared notebook tools:

```bash
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -e . jupyterlab ipykernel matplotlib seaborn
python -m ipykernel install --user --name ruddy-tutorials --display-name "Ruddy tutorials"
```

Polars, NumPy, pandas, scikit-learn, SciPy, and statsmodels come from Ruddy's core dependencies in [`pyproject.toml`](../pyproject.toml). For notebooks 01 and 03, add Roxy:

```bash
python -m pip install roxylib
```

For notebook 02, add Sylphy, PyTorch, and Ruddy's supported `manifold` extra (UMAP):

```bash
python -m pip install -e ".[manifold]" sylphy "torch>=2.10,<3" "transformers>=4.48,<5"
```

Choose a PyTorch build appropriate for your CPU or CUDA installation using [PyTorch's installation selector](https://pytorch.org/get-started/locally/). Sylphy declares PyTorch and Transformers in its `embeddings` extra. The command above installs the two packages needed by this ESM2 workflow without the other model backends in that extra. The notebook selects CUDA and float16 when CUDA is available, otherwise CPU and float32. CPU execution of 16,556 sequences and nonlinear projections can take much longer. The first model run needs internet access to acquire `facebook/esm2_t6_8M_UR50D` through Hugging Face; subsequent runs can use its local cache. The checkpoint and generated embeddings are not bundled or committed.

Open JupyterLab from the repository root or `tutorials/` and select the **Ruddy tutorials** kernel:

```bash
python -m jupyter lab
```

All notebooks locate the single bundled CSV under `tutorials/data/demo_ABP/` from either working directory. They do not require the original centralized tutorial repository. Execute cells in order in a fresh kernel.

## Dataset and provenance

The bundled [CSV](data/demo_ABP/abp_sequences.csv) has 16,556 unique canonical peptide sequences: 8,278 positive and 8,278 negative labels. It has no duplicate sequences, conflicting labels, or missing labels. The original [metadata](data/demo_ABP/metadata.json) records 33,112 collected records before deduplication and names [UniDL4BioPep](https://github.com/dzjxzyd/UniDL4BioPep) as the source, with the [associated publication](https://academic.oup.com/bib/article/24/3/bbad135/7107929) and MIT license. These historical counts and source statements are preserved from the supplied metadata.

## Interpretation and resources

The analyses are exploratory. PCA explains variance in a linear projection; UMAP and t-SNE are nonlinear visualizations, not significance tests. Centroid markers summarize plotted coordinates. PERMANOVA and PERMDISP use the same reproducible stratified sample of rows from the full-dimensional standardized embedding space, and a PERMANOVA result needs interpretation alongside dispersion. Their statistics describe the selected observations, not a full-dataset test. Notebook 03 uses labels to prioritize descriptors; predictive use must fit every selection and scaling decision within training folds, without using held-out labels.

Notebook 02 embeds and projects all 16,556 observations. For PERMANOVA/PERMDISP only, `INFERENCE_MAX_SAMPLES = 1000` and `RANDOM_STATE = 42` select a reproducible stratified sample (500 per label for this balanced CSV). The same IDs and all 320 standardized features feed both tests with Euclidean distance, 999 permutations, and minimum group size three. The selected IDs, source row indices, and class counts are available in `inference_selection` and `inference_counts`. Raising the cap increases memory and runtime; setting it at or above 16,556 requests full-dataset inference. This sampling is explicit and results can vary with the selected sample. The notebooks keep results in memory by default. If you export figures, embeddings, or model files, put them under `tutorials/outputs/` or `tutorials/.cache/`; these paths are ignored by Git.
