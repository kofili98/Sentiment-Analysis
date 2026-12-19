# Blog Post Draft: Classical ML vs. Fine-Tuned DistilBERT vs. Open LLMs (Ollama & vLLM) — What Does Extra Accuracy Actually Cost?

---

## The Problem

When developers upgrade a classic NLP pipeline—like TF-IDF + Logistic Regression on 50,000 IMDB movie reviews—to modern open-source AI models, the hardest question isn't *"Can I get higher accuracy?"* It's:

> **Does a fine-tuned transformer beat TF-IDF Logistic Regression enough to justify GPU training, VRAM overhead, and serving complexity—and where do small open generative LLMs like Qwen2.5-3B fit?**

I started with an existing R-based IMDB sentiment project (88.4% baseline accuracy with LDA topic modeling) and rebuilt the workflow in Python on a **frozen, leak-free 10,000-review test split** (`36,000` train / `4,000` val / `10,000` test, exact 50:50 balance) so every model tier could be compared fairly on the same **Tesla T4 (16 GB VRAM, CUDA 13.0)**.

## 1. Freezing a Fair Baseline (and Catching Leakage)

Before touching a GPU, I audited the original R scripts and spotted two quiet issues common in early ML projects:
1. TF-IDF was fit on the full corpus before splitting train and test, leaking test vocabulary statistics.
2. Text preprocessing stripped stopwords and lemmatized words—helpful for bag-of-words, but harmful for transformers that depend on negation (*"not good"*) and sentence structure.

In Python (`src/prepare_data.py`), I stripped only HTML `<br />` tags, froze the stratified split in `data/splits.json`, and ran a leak-free `scikit-learn` TF-IDF + Logistic Regression baseline (`src/train_baseline.py`).

**Baseline result:** **90.49% accuracy**, **0.9059 F1**, and **0.9652 ROC-AUC** in **23.99 seconds** on CPU, producing a **1.11 MB** model with **1.15 ms P50** single-request latency and **4,786.7 req/s** batch throughput.

## 2. Fine-Tuning DistilBERT on a Free Colab T4

Using PyTorch and Hugging Face `Trainer` (`src/train_distilbert.py`), I fine-tuned `distilbert-base-uncased` (66M parameters) with dynamic padding, `fp16=True` (since T4 Turing GPUs lack native `bf16`), `lr=2e-5`, batch size `16`, `3` epochs, `675` warmup steps (computed explicitly because `transformers` v5.15+ removed `warmup_ratio`), and two random seeds (`42` and `123`):

- **Seed 42:** **91.35% accuracy**, **0.9171 F1**, **0.9762 ROC-AUC**, **740.49 s** (12.3 min), **1.676 GB** peak VRAM.
- **Seed 123:** **92.03% accuracy**, **0.9213 F1**, **0.9753 ROC-AUC**, **756.25 s** (12.6 min), **1.682 GB** peak VRAM.
- **2-seed average:** **91.69% accuracy** (±0.34 pp) and **0.9758 ROC-AUC**—a **+1.20 percentage point** gain over leak-free Python TF-IDF at **~31x longer training time** and **1.68 GB GPU VRAM**.

## 3. Error Analysis: The 256-Token Truncation Trap

At first glance, +0.86 pp on seed 42 looked like diminishing returns. Then I ran the **token-length audit** and **length-bucket accuracy breakdown** (`src/evaluate_and_error_analysis.py`)—and uncovered the real culprit:

- **40.80%** of IMDB reviews exceed 256 DistilBERT tokens (P50 = 222, P75 = 362, P90 = 588, P95 = 762).
- On short and medium reviews (`<=100` words and `101–200` words), DistilBERT beat TF-IDF by **nearly 3 full percentage points** (`94.11%` vs. `91.13%`, and `93.24%` vs. `90.31%`).
- On long reviews (`>350` words, n=1,654), truncation cut off the reviewer's final verdict—dropping DistilBERT to **85.85%** while TF-IDF stayed at **91.48%**, a **5.62 percentage point swing**.

Cross-tabulating against **7 LDA topics** showed DistilBERT gained most on conversational opinions (Topic 1: `93.15%` vs. `91.60%`) and comedy/series praise (Topic 5: `93.67%` vs. `91.59%`), while TF-IDF still edged out DistilBERT on heavily negative scene/plot criticism (Topic 3, 15.9% positive: `91.91%` vs. `89.86%`).

## 4. Serving Reality Check: FastAPI vs. Ollama vs. vLLM on the Same T4

Because **Ollama and vLLM are built for generative decoder LLMs rather than BERT-style encoders**, I benchmarked two realistic serving tracks on the **same Tesla T4 GPU** across the **same 64 test reviews** at concurrency `1, 4, 8, 16` (`src/benchmark_serving.py`):

- **Track A — Fine-Tuned DistilBERT (`FastAPI + PyTorch FP16`, 1.68 GB VRAM):**
  - Peaked at **120.51 req/s** at concurrency 4 (`32.2 ms` P50, `46.8 ms` P99), then queued to `227.2 ms` P99 at concurrency 16 (`100.9 req/s`). Sample accuracy: **89.06%**, **100%** format compliance.
- **Track B1 — Zero-Shot `qwen2.5:3b` via Ollama (`llama.cpp`, 4-bit GGUF, 2.14 GB VRAM):**
  - Hit **92.19%** zero-shot accuracy and **100%** format compliance with zero training!
  - Scaled from **7.38 req/s** (`133.5 ms` P50) at c=1 to **29.72 req/s** (`266.1 ms` P50, `282.8 ms` P99) at c=8, then slowed to **24.67 req/s** (`639.6 ms` P50, `690.3 ms` P99) at c=16.
- **Track B2 — Zero-Shot `Qwen/Qwen2.5-3B-Instruct` via vLLM (FP16 `--enforce-eager`, 13.09 GB VRAM):**
  - Hit **90.62%** zero-shot accuracy and **100%** format compliance.
  - Started slower at c=1 (**4.40 req/s**, `195.1 ms` P50) because FP16 reads more memory bandwidth than 4-bit GGUF on a T4, then scaled **6.86x** to **30.19 req/s** (`259.8 ms` P50) at c=8—and cut median latency by **42%** vs. Ollama at c=16 (`369.2 ms` vs. `639.6 ms` P50, `26.28` vs. `24.67 req/s`), though P99 spiked to `1,357 ms` under batch queueing without CUDA graphs.

**Why didn't vLLM beat Ollama by 10x–20x here?** Published 10x–20x vLLM wins happen on **decode-bound** workloads (generating hundreds of output tokens) at matched precision. Sentiment classification generates **1–2 output tokens**, making it **prefill-bound**—and Ollama ran 4-bit GGUF (`2.14 GB`) while vLLM ran FP16 (`13.09 GB`). Measuring your own workload beats quoting generic benchmarks every time.

## Takeaway: A Practical Decision Rule

- **Need sub-2 ms CPU latency, a 1 MB artifact, and ~90.5% accuracy?** Leak-free TF-IDF + Logistic Regression is hard to beat.
- **Need 93–94% accuracy at 120+ req/s on a single GPU?** Fine-tune a small encoder (DistilBERT), **audit token lengths before picking `max_length`**, and graduate from FastAPI to dynamic batching past concurrency ~4.
- **Need zero-shot accuracy (>90%) with zero training data?** Serve a 3B open LLM (`Qwen2.5-3B`)—use **Ollama** for fast local prototyping and low-VRAM 4-bit serving, and **vLLM / SGLang** when concurrency climbs or outputs get longer.

Full code, executed Colab notebook, and PM readiness docs: `https://github.com/kofili98/Sentiment-Analysis`

---

## Optional LinkedIn Launch Summary

I expanded my IMDB sentiment analysis project into a 3-tier open-model benchmark on a frozen 10,000-review test split and a single Tesla T4 GPU (CUDA 13.0):

1. **Leak-free TF-IDF + Logistic Regression:** 90.49% accuracy, 0.9652 ROC-AUC, 24s CPU train time (1.15 ms P50).
2. **Fine-tuned DistilBERT (PyTorch + HF Trainer, FP16):** 91.69% 2-seed avg accuracy, 1.68 GB VRAM (~12.5 min/run), **120.5 req/s** peak via FastAPI.
3. **Zero-shot Qwen2.5-3B (Ollama vs. vLLM on the same T4):** 90.6%–92.2% zero-shot accuracy with **100%** single-word format compliance—outscoring fine-tuned DistilBERT (`len=256`, 89.1%) on the same 64-review slice with zero training!

Two findings I didn't expect until I measured them:
- **The 256-token truncation trap:** 40.8% of IMDB reviews exceed 256 tokens. DistilBERT beat TF-IDF by **+3.0 pp** on reviews ≤200 words (93–94%), then dropped to 85.85% on reviews >350 words—losing to TF-IDF (91.48%) by **5.62 pp**.
- **Prefill-bound serving nuance:** Because classification outputs 1–2 tokens, 4-bit Ollama (`2.14 GB` VRAM) beat FP16 vLLM (`13.09 GB`) at concurrency 1–4, while vLLM scaled **6.86x** to edge out Ollama at concurrency 8–16 and cut median P50 latency by **42%** at concurrency 16 (`369 ms` vs. `640 ms`).

Repo, executed Colab notebook, Open-Model Readiness Checklist, and DevEx Friction Log: `https://github.com/kofili98/Sentiment-Analysis`
#OpenModels #PyTorch #HuggingFace #vLLM #Ollama #ProductManagement #AI
