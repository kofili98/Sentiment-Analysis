# Open-Model Sentiment Analysis: Classical ML vs. Fine-Tuned Encoder vs. Open LLM Serving

An end-to-end open-model evaluation, fine-tuning, and inference benchmarking project built on the [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Kaggle mirror of the Stanford Large Movie Review Dataset, Maas et al., ACL 2011). Designed to answer a practical product and engineering trade-off:

> **Research Question:** *Does a fine-tuned open transformer (`distilbert-base-uncased`) beat a leak-free TF-IDF Logistic Regression baseline on IMDB sentiment, how does it compare against zero-shot open generative LLMs (`Qwen2.5-3B-Instruct`), and what does each tier cost in GPU VRAM, latency, and serving complexity?*

> **Migration Note:** This expansion modernizes the original R-based repository (`legacy_r/` or root `*.R` scripts) into a reproducible Python workflow using **PyTorch, Hugging Face (`transformers`, `datasets`), scikit-learn, FastAPI, Ollama, and vLLM/SGLang**, fixing a TF-IDF train/test leakage issue in the original R scripts and freezing a single stratified 72/8/20 split (`36,000` train / `4,000` val / `10,000` test, exact 50:50 class balance) across all models.

## Key Findings (Tesla T4: 16 GB GDDR6 / 15.0 GiB Usable, CUDA 13.0)

* **Leak-free Python TF-IDF + Logistic Regression reached 90.49% accuracy** (0.9652 ROC-AUC) in **23.99 s** on CPU with a **1.11 MB** artifact and **1.15 ms** P50 single-request latency, beating the prior 88.4% R baseline.

* **Fine-tuned DistilBERT (`max_length=256`, FP16 on Tesla T4) averaged 91.69% accuracy** (0.9758 ROC-AUC) across two seeds (`91.35%` on seed 42, `92.03%` on seed 123), using **1.68 GB peak VRAM** and **~12.5 minutes** per 3-epoch run (+1.20 pp over Python TF-IDF, +3.29 pp over the prior R baseline).

* **Truncation at 256 tokens hid DistilBERT's true upside:** Our token-length audit showed **40.80%** of IMDB reviews exceed 256 tokens (P50 = 222, P75 = 362, P90 = 588, P95 = 762). On reviews `<=200` words, DistilBERT beat TF-IDF by **~3.0 percentage points** (`94.11%` vs. `91.13%` on `<=100w`; `93.24%` vs. `90.31%` on `101-200w`). On reviews `>350` words, truncation caused DistilBERT to drop to **85.85%**, losing to TF-IDF (**91.48%**) by **5.62 percentage points**.

* **Zero-shot Qwen2.5-3B was directionally competitive with fine-tuned DistilBERT (`len=256`) on the 64-review serving slice:** On the same 64 test reviews, zero-shot `Qwen2.5-3B` scored **92.19% (59/64)** via Ollama (4-bit GGUF) and **90.62% (58/64)** via vLLM (FP16) with **100% parseable** outputs (lenient parser) and zero training, vs. **89.06% (57/64)** for fine-tuned DistilBERT (`len=256`). Because a 1–2 review gap at `n=64` carries a ~±7 pp 95% confidence interval, these accuracies are statistically indistinguishable, a powered accuracy comparison requires `n >= 500` (command in Reproduce Step 6).

* **Prefill-bound serving reality check (Ollama vs. vLLM vs. DistilBERT on the same T4):** Because single-word classification generates only 1–2 output tokens, the workload is **prefill-bound** rather than decode-bound. Fine-tuned DistilBERT (FastAPI FP16) led raw throughput at **120.51 req/s** (`4x` faster than either 3B LLM). Between the two LLM engines, **Ollama (4-bit GGUF, 2.14 GB VRAM)** was faster at low concurrency (`7.38` vs. `4.40 req/s` at c=1) due to lower memory bandwidth cost, while **vLLM (FP16, `--enforce-eager`, 13.09 GB VRAM)** scaled **6.86x** from c=1 to c=8 (`30.19 req/s` peak) and cut median latency by **42%** vs. Ollama at concurrency 16 (`369.2 ms` vs. `639.6 ms` P50).

## Repository Structure

```text
.
├── LICENSE                              # MIT License (code); model weights & IMDB follow upstream licenses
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
│   └── colab_script.ipynb               # Executed Google Colab T4 GPU walkthrough (Tracks A & B)
├── docs/
│   ├── model_readiness_checklist.md     # PM Artifact: Open-model readiness & hardware/VRAM matrix
│   ├── devex_friction_log.md            # PM Artifact: Developer friction log -> Product Requirements
│   └── blog_post.md                     # Technical tutorial + LinkedIn launch summary
└── requirements.txt                     # Colab CUDA 13.0 / PyTorch 2.14+ / Transformers 5.x dependencies
```

## Results Summary (Frozen 10,000-Review Test Set & 64-Review Serving Slice)

| Model Tier | Engine / Stack | Accuracy | F1 | ROC-AUC | Train Time | Peak VRAM | Batch Throughput (10k) | Single-Req P50 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Prior R Baseline (reference) | R `tm` + `glm` | 88.40% | — | — | — | CPU | — | — |
| TF-IDF + Logistic Regression | scikit-learn (leak-free) | **90.49%** | 0.9059 | 0.9652 | 23.99 s | CPU | 4,786.7 req/s | 1.15 ms |
| DistilBERT (seed 42, len=256) | PyTorch + HF Trainer (FP16, T4) | **91.35%** | 0.9171 | 0.9762 | 740.49 s | 1.68 GB | 526.7 req/s | 7.71 ms |
| DistilBERT (seed 123, len=256) | PyTorch + HF Trainer (FP16, T4) | **92.03%** | 0.9213 | 0.9753 | 756.25 s | 1.68 GB | 524.5 req/s | — |
| DistilBERT (2-seed mean) | PyTorch + HF Trainer (FP16, T4) | **91.69%** | 0.9192 | 0.9758 | 748.37 s | 1.68 GB | 525.6 req/s | 7.71 ms |
| Qwen2.5-3B (zero-shot, 4-bit) | Ollama (`llama.cpp`, T4) | 92.19%\* (59/64) | — | — | 0 s | 2.14 GB | — | 133.53 ms |
| Qwen2.5-3B-Instruct (zero-shot, FP16) | vLLM (`--enforce-eager`, T4) | 90.62%\* (58/64) | — | — | 0 s | 13.09 GB | — | 195.06 ms |

*\*Zero-shot accuracy measured on the 64-review serving benchmark slice (on the same 64 reviews, fine-tuned DistilBERT `seed_42_len_256` scored `89.06%`, 57/64). With `n=64` (~±7 pp 95% CI), these three slice accuracies are statistically indistinguishable; throughput and latency figures are unaffected by sample size.*

### Error Analysis Breakdown (Seed 42 vs. TF-IDF on 10,000 Test Reviews)

* **Agreement / Disagreement:** Both correct: **8,576** (`85.76%`) | DistilBERT fixed baseline error: **559** (`5.59%`) | Baseline beat DistilBERT: **473** (`4.73%`) | Both wrong: **392** (`3.92%`).

#### Accuracy by Review Length Bucket (`max_length=256` Truncation Impact)

| Review Length Bucket | Count | TF-IDF Accuracy | DistilBERT Accuracy | Delta (DistilBERT − TF-IDF) |
| ----- | ----- | ----- | ----- | ----- |
| `<=100w` | 1,308 | 91.13% | **94.11%** | **+2.98 pp** |
| `101-200w` | 4,704 | 90.31% | **93.24%** | **+2.93 pp** |
| `201-350w` | 2,334 | 89.80% | **89.89%** | +0.09 pp |
| `>350w (likely truncated)` | 1,654 | **91.48%** | 85.85% | **-5.62 pp** |

#### 7-Topic LDA Error Audit

| Topic | Top Terms | Reviews | Actual Positive Rate | TF-IDF Acc | DistilBERT Acc |
| ----- | ----- | ----- | ----- | ----- | ----- |
| 0 | `war, man, film, american, john, life, world, best` | 486 | 75.7% | 87.04% | 87.86% |
| 1 | `movie, just, like, good, bad, really, movies, don` | 3,272 | 29.7% | 91.60% | **93.15%** |
| 2 | `like, just, man, old, time, gets, girl, woman` | 1,080 | 50.3% | 86.48% | 86.57% |
| 3 | `film, like, scene, just, bad, people, make, films` | 927 | 15.9% | **91.91%** | 89.86% |
| 4 | `film, movie, story, life, love, like, characters...` | 1,898 | 76.8% | 91.10% | **92.15%** |
| 5 | `film, great, best, series, time, comedy, good...` | 1,201 | 80.6% | 91.59% | **93.67%** |
| 6 | `film, horror, films, good, story, time, plot...` | 1,136 | 48.0% | 89.26% | 89.61% |

### Serving Concurrency Comparison (Same Tesla T4, 64 Sampled Test Requests)

| Backend | Model & Precision | Peak VRAM | C=1 (P50 / P99 / req/s) | C=4 (P50 / P99 / req/s) | C=8 (P50 / P99 / req/s) | C=16 (P50 / P99 / req/s) | Parseable (Lenient)† |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **FastAPI + PyTorch** | DistilBERT-base (FP16) | 1.68 GB | 7.7 ms / 108.1 ms\* / 83.1 | **32.2 ms / 46.8 ms / 120.5** | 71.6 ms / 119.8 ms / 105.9 | 152.6 ms / 227.2 ms / 100.9 | 100% |
| **Ollama** (`llama.cpp`) | `qwen2.5:3b` (4-bit GGUF) | 2.14 GB | 133.5 ms / 216.0 ms / 7.38 | 132.2 ms / 161.1 ms / 29.62 | 266.1 ms / 282.8 ms / 29.72 | 639.6 ms / 690.3 ms / 24.67 | 100% |
| **vLLM** (`--enforce-eager`) | `Qwen/Qwen2.5-3B-Instruct` (FP16) | 13.09 GB | 195.1 ms / 867.7 ms\* / 4.40 | 249.3 ms / 373.7 ms / 14.66 | **259.8 ms / 282.9 ms / 30.19** | **369.2 ms** / 1357.4 ms / **26.28** | 100% |

*\*C=1 P99 spikes on DistilBERT (`108.1 ms`) and vLLM (`867.7 ms`) reflect first-request CUDA kernel cold-start overhead. vLLM pre-allocates 85% of usable T4 VRAM (`13.09 GB` of `15.0 GiB` usable / `16 GB` physical GDDR6) for its PagedAttention KV cache.*
*†The recorded 64-request run used `parse_llm_label` (lenient substring check with `max_tokens=4`). `src/benchmark_serving.py` now logs `strict_format_compliance_rate` (exact single-word match) separately from `parseable_rate` for future runs (see PRD-03 in the DevEx Friction Log).*

## Reproduce in Google Colab (Tesla T4 GPU)

All experiments, fine-tuning runs, and Track A / Track B serving benchmarks were executed end-to-end in **Google Colab** using [notebooks/colab\_script.ipynb](https://github.com/kofili98/Sentiment-Analysis/blob/main/notebooks/colab_script.ipynb) on an **NVIDIA Tesla T4 (16 GB GDDR6 / 15.0 GiB usable in `nvidia-smi`, CUDA 13.0)** runtime.

### 1. Colab Runtime & Environment Setup

1. Open [notebooks/colab\_script.ipynb](https://github.com/kofili98/Sentiment-Analysis/blob/main/notebooks/colab_script.ipynb) in Google Colab and switch the hardware accelerator via **Runtime → Change runtime type → T4 GPU**.
2. Verify the GPU, clone the repository, and install dependencies directly into the Colab container; no virtual environment (`venv`) is required:

```python
!nvidia-smi
!git clone https://github.com/kofili98/Sentiment-Analysis.git
%cd Sentiment-Analysis
!pip install -q -r requirements.txt
```

3. Download the [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) from Kaggle (`50,000` rows with `review` and `sentiment` columns) and place the CSV at `data/IMDB_Dataset.csv` (either by uploading it to the Colab session or copying it from mounted Google Drive).
4. *(Optional)* Add a Hugging Face read token named `HF_TOKEN` in Colab's **Secrets** sidebar (key icon) and load it into the session to avoid unauthenticated Hub download rate limits:

```python
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

### 2. Freeze Data Split & Audit Token Lengths

```python
!python3 -m src.prepare_data --config configs/config.yaml --audit-tokens
```

### 3. Run Leak-Free TF-IDF Baseline

```python
!python3 -m src.train_baseline --config configs/config.yaml
```

### 4. Fine-Tune DistilBERT (T4 GPU, FP16)

```python
!python3 -m src.train_distilbert --config configs/config.yaml --seeds 42 123
# Optional length ablation (512 tokens vs. 256 tokens):
!python3 -m src.train_distilbert --config configs/config.yaml --seeds 42 --max-length 512
```

### 5. Run Evaluation & Error Analysis

```python
!python3 -m src.evaluate_and_error_analysis \
  --baseline-dir results/baseline \
  --distilbert-run-dir results/distilbert/seed_42_len_256
```

This writes three inspection tables to `results/analysis/`: `length_bucket_audit.csv`, `lda_topic_error_audit.csv`, and `distilbert_error_samples.csv` (top 30 high-confidence misclassified reviews), which are displayed inline in **Cell 9** of [notebooks/colab\_script.ipynb](https://github.com/kofili98/Sentiment-Analysis/blob/main/notebooks/colab_script.ipynb).

### 6. Serve & Benchmark Concurrency (Single-GPU Sequential Flow)

Because Colab provides a single Tesla T4 (15.0 GiB usable VRAM), start each inference server in the background inside the notebook and **stop it before launching the next engine** to avoid VRAM contention.

**Track A: Fine-Tuned DistilBERT (FastAPI + PyTorch FP16):**

```python
!nohup env MODEL_DIR=results/distilbert/seed_42_len_256/best_model \
  uvicorn src.serve_distilbert:app --host 0.0.0.0 --port 8000 > /tmp/distilbert_server.log 2>&1 &
!sleep 10
!python3 -m src.benchmark_serving --backend distilbert --concurrency 1 4 8 16 --num-requests 64
!pkill -f uvicorn
```

**Track B1: Ollama (`qwen2.5:3b`, 4-bit GGUF):**

```python
# Colab Linux containers require zstd before running the Ollama installer
!apt-get update -qq && apt-get install -y -qq zstd
!curl -fsSL https://ollama.com/install.sh | sh
!nohup ollama serve > /tmp/ollama.log 2>&1 &
!sleep 5
!ollama pull qwen2.5:3b
!python3 -m src.benchmark_serving --backend ollama --model qwen2.5:3b --concurrency 1 4 8 16 --num-requests 64
# Verify GPU offload, then free T4 VRAM before starting vLLM
!ollama ps
!pkill -f ollama
```

**Track B2: vLLM (`Qwen/Qwen2.5-3B-Instruct`, FP16 on Turing T4):**

```python
!pip install -q vllm
!nohup vllm serve Qwen/Qwen2.5-3B-Instruct --port 8001 --dtype half \
  --max-model-len 2048 --gpu-memory-utilization 0.85 --enforce-eager > /tmp/vllm.log 2>&1 &
# Wait ~90–100s until http://127.0.0.1:8001/health returns 200 OK
!python3 -m src.benchmark_serving --backend vllm --model Qwen/Qwen2.5-3B-Instruct --concurrency 1 4 8 16 --num-requests 64
!pkill -f vllm
```

**Optional: Statistically Powered Zero-Shot Accuracy Check (`n = 500`, ~±2.6 pp 95% CI):**

```python
# Run at a single concurrency level (c=8) so 500 reviews finish in ~17s on Ollama/vLLM (~5s on FastAPI)
!python3 -m src.benchmark_serving --backend distilbert --concurrency 8 --num-requests 500
!python3 -m src.benchmark_serving --backend ollama --model qwen2.5:3b --concurrency 8 --num-requests 500
!python3 -m src.benchmark_serving --backend vllm --model Qwen/Qwen2.5-3B-Instruct --concurrency 8 --num-requests 500
```

> **Running Locally (Optional):** The same `src/` modules also run outside Colab on any local Linux/macOS/CUDA machine. Create a virtual environment (`python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`) and run the commands above without the leading `!` prefix.

## Product Management & Ecosystem Artifacts

* [Open-Model Readiness Checklist \& Hardware Matrix](https://github.com/kofili98/Sentiment-Analysis/blob/main/docs/model_readiness_checklist.md) — Compares DistilBERT, Qwen2.5-3B-Instruct, Gemma-2-2B-it, and NVIDIA Nemotron-Mini-4B-Instruct across verified checkpoint licenses, VRAM budgets, quantization, and serving engine support.

* [Developer Friction Log \& Product Requirements](https://github.com/kofili98/Sentiment-Analysis/blob/main/docs/devex_friction_log.md) — Captures real friction hit during Colab CUDA 13.0 setup, `transformers` v5 migration, 256-token truncation, lenient label-parser masking (PRD-03), Ollama `zstd` setup, and prefill-bound vLLM vs. Ollama serving, translated into actionable PM requirements.

* [Blog Post](https://github.com/kofili98/Sentiment-Analysis/blob/main/docs/blog_post.md) — Developer walkthrough populated with the complete Track A & B Tesla T4 benchmark results.

## Limits & Known Caveats

* **Truncation at 256 tokens:** Empirically truncated 40.80% of IMDB reviews and caused a 5.62 pp drop vs. TF-IDF on reviews >350 words; running the `--max-length 512` ablation is the immediate next experiment.

* **Multi-seed variance:** Accuracy varied by 0.68 pp between seed 42 (91.35%, FP=650/FN=215) and seed 123 (92.03%, FP=463/FN=334), highlighting why single-seed transformer benchmarks can be misleading.

* **Small serving-slice sample size (`n=64`) & lenient parser:** The 64-review serving slice is sufficient for latency and throughput benchmarking, but its ~±7 pp 95% CI cannot separate 57/64, 58/64, and 59/64 accuracy; rerun with `--num-requests 500` for a powered accuracy comparison and strict single-word compliance logging.

* **Quantization & workload caveat in Track B:** Ollama served 4-bit GGUF (`2.14 GB` VRAM) while vLLM served FP16 (`13.09 GB` VRAM, `--enforce-eager`) on a 1–2 output-token prefill-bound task. Published 10x–20x vLLM speedups over Ollama occur on long multi-token generation workloads at matched precision and higher concurrency.

* **Dataset & licensing scope:** Data is sourced from the [IMDB Dataset of 50K Movie Reviews on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (originally published by Maas et al., ACL 2011). IMDB is binary English movie-review sentiment; results do not directly generalize to multi-class, multilingual, or domain-shifted customer support text without re-evaluation. Repository code is MIT-licensed ([LICENSE](https://github.com/kofili98/Sentiment-Analysis/blob/main/LICENSE)); `Qwen/Qwen2.5-3B-Instruct` uses the non-commercial Qwen Research License (use `Qwen2.5-1.5B/7B` Apache 2.0 or `Nemotron-Mini-4B-Instruct` for commercial deployments).