# Persian Robustness

[Final report (PDF)](report/Persian-Robustness-Report.pdf)

This experiment measures the sensitivity of Qwen3-Embedding-0.6B to Persian
spelling changes on the Persian NoMIRACL development split. Each query keeps
its judged passages fixed. The results describe reranking within these sets.

## Reproduce from local data

Use Python 3.14.10 and the versions in [requirements.txt](requirements.txt).
The verified local kernel uses `~/.global-venv/bin/python` with PyTorch
2.14.1+cu130. CPU is sufficient for replay. To register a separate kernel
from the project root for an existing Jupyter or VS Code installation:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name persian-robustness
python -m unittest discover -s tests
```

Select that kernel. Start each notebook with a fresh kernel in the project
root or `notebooks/` and run cells top to bottom. Leave `PERSIAN_ENCODE` and
`PERSIAN_OUTPUT` unset for read-only replay. Saved cell outputs and execution
counts are historical. The current cell order defines the run.

1. [Explore data](notebooks/01_data_exploration.ipynb) reads
   `data/processed/nomiracl_fa_dev_relevant/` (632 queries, 6,571 pairs)
   and `data/processed/nomiracl_fa_dev_non_relevant/` (760 queries, 7,600 pairs)
   with Hugging Face Datasets. Only if a split is missing, setting
   `DOWNLOAD_MISSING = True` enables the original remote dataset script
   (`miracl/nomiracl`, configuration `persian`, splits `dev.relevant` and
   `dev.non_relevant`). This requires network access and trust in that
   script. Use the supplied snapshots for historical comparisons.
2. [Check variants](notebooks/02_perturbations.ipynb) checks replacements,
   changed indices and row alignment. Each transformation starts from the
   original and replaces all occurrences independently.
3. [Inspect candidates](notebooks/03_evaluation_design.ipynb) counts passages,
   checks overlap and plots the candidate distribution.
4. [Evaluate](notebooks/04_model_evaluation.ipynb) can also run independently
   with the two local splits and the seven files below. It checks ordered
   cache texts, scores on CPU, and compares all five tables in memory
   (absolute tolerance 1e-7, relative tolerance 1e-6). Missing caches stop
   replay. Model loading and token inspection are skipped.

### Historical files

All paths below are relative to [results/qwen3_0.6b_zeroshot/](results/qwen3_0.6b_zeroshot/).

| File | Contents |
| --- | --- |
| query_embeddings.pt | 3,783 distinct query strings and 1,024-dimensional vectors |
| passage_embeddings.pt | 13,527 distinct passage texts and vectors, titles excluded |
| evaluation_results.csv | 5,568 rows keyed by split, zero-based row_idx and variant |
| raw_scores.csv | 56,684 scores with docid, binary label and one-based rank |
| relevant_bootstrap.csv | 9 affected-subset estimates for paired effectiveness changes |
| non_relevant_bootstrap.csv | 3 affected-subset estimates for maximum score shifts |
| threshold_analysis.csv | 12 query-level false-positive comparisons |

### Optional separate output

Set `PERSIAN_OUTPUT` to an absolute, **nonexistent** directory before starting
the kernel to export five CSVs instead of checking them. To regenerate
embeddings as well, explicitly set `PERSIAN_ENCODE=1` with a fresh output
path and local model files in `~/models/Qwen3-Embedding-0.6B` or
`QWEN_MODEL_PATH`. This runs full inference. The historical configuration
uses BF16, named prompts `query` and `document` (empty document prefix),
batch sizes 32 and 4 respectively, then FP32 L2 normalization. Cached files
store strings and vectors only. They do not establish an exact model
revision or guarantee identical values across devices and batch layouts.

## Interpretation and checks

Variant order is original, Yeh (U+06CC → U+064A), Kaf (U+06A9 → U+0643),
then ZWNJ (U+200C → U+0020). Dot products are ranked in descending order
with lexical document ID breaking ties. Kendall’s tau-b uses the tied scores.
All deltas subtract the original for the same split and row. Affected means
the transformation changed the string. The affected subsets differ.

RR@10, Recall@5 and binary nDCG@10 are undefined for rows without positives
and are left missing. On that split a false positive means maximum score
≥ the threshold. Thresholds use the 80th, 90th, 95th and 99th percentiles
of the 760 original maxima, evaluated on those same queries. They are
descriptive. Bootstrap intervals use 10,000 paired query-level resamples
of affected rows, seed 42 and pointwise 95% percentile limits.

### Historical example differences

- In notebook 04 the old non-relevant example (row 77) passed the literal
  prefix `document`. Its saved scores and derived metrics are obsolete.
  Replay uses the main passage cache. The original maximum is 0.531227
  in the CSV versus 0.541958 in the old display. The main run already used
  the correct named prompt.
- For relevant row 331, the PDF's Yeh embedding similarity of 0.8580 matches
  the separate sample run (0.857998). The full cached evaluation gives
  0.857665 (0.8577 rounded). The nDCG@10 gain rounds to 0.0803 in both.
  Use the CSV for the full run. Both examples now reuse the main vectors.
