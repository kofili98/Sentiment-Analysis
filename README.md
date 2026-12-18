# Open-Model Sentiment Analysis: Classical ML vs. Fine-Tuned Encoder vs. Open LLM Serving

An end-to-end open-model evaluation, fine-tuning, and inference benchmarking project built on the 50,000-review IMDB dataset. Designed to answer a practical product and engineering trade-off:

> **Research Question:** *Does a fine-tuned open transformer (`distilbert-base-uncased`) beat a leak-free TF-IDF Logistic Regression baseline on IMDB sentiment, how does it compare against zero-shot open generative LLMs (`Qwen2.5-3B-Instruct`), and what does each tier cost in GPU VRAM, latency, and serving complexity?*

> **Migration Note:** This expansion modernizes the original R-based repository (`legacy_r/` or root `*.R` scripts) into a reproducible Python workflow using **PyTorch, Hugging Face (`transformers`, `datasets`), scikit-learn, FastAPI, Ollama, and vLLM/SGLang**, fixing a TF-IDF train/test leakage issue in the original R scripts and freezing a single stratified split across all models.

## Repository Structure

```
.
├── configs/config.yaml                  # Centralized paths, seeds, hyperparameters, serving URLs
├── data/                                # Place IMDB_Dataset.csv here (gitignored); splits.json generated here
├── src/
│   ├── prepare_data.py                  # Step 1 & 3: HTML cleanup, frozen 72/8/20 split, token-length audit
│   ├── train_baseline.py                # Step 1: Leak-free Python TF-IDF + Logistic Regression baseline
│   ├── train_distilbert.py              # Step 4: PyTorch + HF Trainer fine-tuning (FP16, multi-seed, VRAM logs)
│   ├── evaluate_and_error_analysis.py   # Step 5: Confusion matrices, length buckets, 7-topic LDA audit, 30 error CSV
│   ├── serve_distilbert.py              # Step 6A: FastAPI + PyTorch FP16 inference server
│   └── benchmark_serving.py             # Step 6B: Async concurrency benchmark (DistilBERT, Ollama, vLLM, SGLang)
├── notebooks/
│   └── colab_end_to_end.ipynb           # Free Google Colab T4 GPU walkthrough
├── docs/
│   ├── model_readiness_checklist.md     # PM Artifact: Open-model readiness & hardware/VRAM matrix
│   ├── devex_friction_log.md            # PM Artifact: Developer friction log -> Product Requirements
│   └── blog_post_draft.md               # Technical tutorial draft + LinkedIn summary
└── requirements.txt                     # Pinned Python dependencies
```

## Results Summary (Frozen 10,000-Review Test Set)

*Run the reproduction commands below and replace `[TBD]` entries with your logged outputs from `results/`.*

| Model Tier | Engine / Stack | Accuracy | F1 | ROC-AUC | Train Time | Peak VRAM | Single-Req P50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prior R Baseline (reference) | R `tm` + `glm` | 88.4% | — | — | — | CPU | — |
| TF-IDF + Logistic Regression | scikit-learn (leak-free) | [TBD] | [TBD] | [TBD] | [TBD] s | CPU | [TBD] ms |
| DistilBERT (seed 42, len=256) | PyTorch + HF Trainer (FP16) | [TBD] | [TBD] | [TBD] | [TBD] s | [TBD] GB | [TBD] ms |
| DistilBERT (seed 123, len=256) | PyTorch + HF Trainer (FP16) | [TBD] | [TBD] | [TBD] | [TBD] s | [TBD] GB | [TBD] ms |
| Qwen2.5-3B-Instruct (zero-shot) | Ollama / vLLM | [TBD]* | — | — | 0 s | [TBD] GB | [TBD] ms |

*\*Zero-shot accuracy measured on the sampled concurrency benchmark subset (`benchmark_serving.py`).*

### Serving Concurrency Comparison (Ollama vs. vLLM vs. DistilBERT API)

| Backend | Model | Concurrency = 1 (P99 / req/s) | Concurrency = 4 (P99 / req/s) | Concurrency = 8 (P99 / req/s) | Concurrency = 16 (P99 / req/s) | Format Compliance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| FastAPI + PyTorch FP16 | DistilBERT-base | [TBD] | [TBD] | [TBD] | [TBD] | 100% |
| Ollama | `qwen2.5:3b` | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| vLLM | `Qwen/Qwen2.5-3B-Instruct` | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |

## Reproduce

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place `IMDB_Dataset.csv` (50,000 rows with `review` and `sentiment` columns) into `data/IMDB_Dataset.csv`.

### 2. Freeze Data Split & Audit Token Lengths

```bash
python3 -m src.prepare_data --config configs/config.yaml --audit-tokens
```

### 3. Run Leak-Free TF-IDF Baseline

```bash
python3 -m src.train_baseline --config configs/config.yaml
```

### 4. Fine-Tune DistilBERT (Run on Colab T4 GPU or Local CUDA GPU)

```bash
python3 -m src.train_distilbert --config configs/config.yaml --seeds 42 123
# Optional length ablation (512 tokens vs 256 tokens):
python3 -m src.train_distilbert --config configs/config.yaml --seeds 42 --max-length 512
```

### 5. Run Evaluation & Error Analysis

```bash
python3 -m src.evaluate_and_error_analysis \
  --baseline-dir results/baseline \
  --distilbert-run-dir results/distilbert/seed_42_len_256
```

Inspect `results/analysis/distilbert_error_samples.csv` (30 high-confidence errors), `length_bucket_audit.csv`, and `lda_topic_error_audit.csv`.

### 6. Serve & Benchmark Concurrency

**Track A — Fine-tuned DistilBERT (FastAPI + PyTorch):**
```bash
MODEL_DIR=results/distilbert/seed_42_len_256/best_model \
uvicorn src.serve_distilbert:app --host 0.0.0.0 --port 8000

python3 -m src.benchmark_serving --backend distilbert
```

**Track B — Open Generative LLM (Ollama vs. vLLM):**
```bash
# Local prototyping with Ollama
ollama pull qwen2.5:3b
python3 -m src.benchmark_serving --backend ollama

# Production-style serving with vLLM (Linux + NVIDIA GPU, >=16 GB VRAM)
pip install vllm
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8001 --dtype half --max-model-len 2048
python3 -m src.benchmark_serving --backend vllm
```

## Product Management & Ecosystem Artifacts

- **[Open-Model Readiness Checklist & Hardware Matrix](docs/model_readiness_checklist.md)** — Compares DistilBERT, Qwen2.5-3B-Instruct, Gemma-2-2B-it, and NVIDIA Nemotron-Mini-4B-Instruct across licenses, VRAM budgets, quantization, and serving engine support.
- **[Developer Friction Log & Product Requirements](docs/devex_friction_log.md)** — Captures hands-on friction across tokenization, T4 fine-tuning, and Ollama/vLLM serving, translated into actionable PM requirements.
- **[Technical Blog Post & Social Launch Draft](docs/blog_post_draft.md)** — Developer walkthrough of the experiment and serving trade-offs.

## Limits & Known Caveats

- **Truncation at 256 tokens:** Reviews longer than ~200 words can lose their concluding verdict sentence; use the `--max-length 512` ablation to measure accuracy vs. training time cost.
- **Architectural boundary in serving:** Ollama and vLLM are optimized for autoregressive decoder LLMs, not BERT-style encoder classifiers. Comparing DistilBERT (FastAPI) alongside Qwen2.5-3B (Ollama vs. vLLM) reflects real production architecture choices rather than forcing an encoder into a decoder engine.
- **Dataset scope:** IMDB is binary English movie-review sentiment; results do not directly generalize to multi-class, multilingual, or domain-shifted customer support text without re-evaluation.
