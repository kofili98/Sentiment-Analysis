# Blog Post Draft: Classical ML vs. Fine-Tuned DistilBERT vs. Open LLMs — What Does Extra Accuracy Actually Cost?

*Publish-ready tutorial draft for Medium, Dev.to, or a personal portfolio site. Fill in the `[TBD]` fields after running your Colab T4 and serving benchmarks.*

---

## The Problem

When developers upgrade a classic NLP pipeline—like TF-IDF + Logistic Regression on 50,000 IMDB movie reviews—to modern open-source AI models, the hardest question isn't *"Can I get higher accuracy?"* It's:

> **Does a fine-tuned transformer beat TF-IDF Logistic Regression enough to justify GPU training, VRAM overhead, and serving complexity—and where do small open generative LLMs like Qwen2.5-3B fit?**

I started with an existing R-based IMDB sentiment project (88.4% baseline accuracy with LDA topic modeling) and rebuilt the workflow in Python on a **frozen, leak-free 10,000-review test split** so every model tier—classical ML, fine-tuned encoder, and served open LLM—could be compared fairly.

## 1. Freezing a Fair Baseline (and Catching Leakage)

Before touching a GPU, I audited the original R scripts and spotted two quiet issues common in early ML projects:
1. TF-IDF was fit on the full corpus before splitting train and test, leaking test vocabulary statistics.
2. Text preprocessing stripped stopwords and lemmatized words—helpful for bag-of-words, but harmful for transformers that depend on negation (*"not good"*) and sentence structure.

In Python (`src/prepare_data.py`), I stripped only HTML `<br />` tags, froze a stratified **72% train / 8% val / 20% test** split (`data/splits.json`), and verified 50:50 class balance across all three partitions.

## 2. Fine-Tuning DistilBERT on a Free Colab T4

Using PyTorch and Hugging Face `Trainer` (`src/train_distilbert.py`), I fine-tuned `distilbert-base-uncased` (66M parameters) with:
- Dynamic padding (`DataCollatorWithPadding`)
- Mixed precision (`fp16=True`, since T4 GPUs do not support native `bf16`)
- Learning rate `2e-5`, batch size `16`, `3` epochs, and validation-based best checkpointing
- Two random seeds (`42` and `123`) to verify stability

**Key numbers from my run:**
- **TF-IDF + Logistic Regression:** `[TBD]`% accuracy, `[TBD]` ROC-AUC, trained in `[TBD]` seconds on CPU.
- **Fine-Tuned DistilBERT (mean across 2 seeds):** `[TBD]`% accuracy, `[TBD]` ROC-AUC, trained in `[TBD]` minutes using `[TBD]` GB peak VRAM on a T4 GPU.

## 3. Error Analysis: Where Models Still Struggle

Pulling 30 high-confidence misclassifications (`src/evaluate_and_error_analysis.py`) and cross-tabulating errors by review length and 7 LDA topics revealed three clear patterns:
1. **Truncation at 256 tokens:** `[Insert finding from length_bucket_audit.csv]`.
2. **Domain & Topic Bias:** Checking whether errors still cluster in the horror / plot-criticism LDA topic (which was only 27% positive in my earlier analysis): `[Insert finding from lda_topic_error_audit.csv]`.
3. **Sarcasm and Mixed Reviews:** `[Insert 1-2 short examples from distilbert_error_samples.csv]`.

## 4. Serving Reality Check: FastAPI vs. Ollama vs. vLLM

A key architectural lesson for anyone deploying open models: **Ollama and vLLM are built for generative decoder LLMs, not BERT-style encoders.** Rather than forcing DistilBERT into an LLM server, I split serving into two realistic tracks (`src/benchmark_serving.py`):
- **Track A (Encoder API):** Fine-tuned DistilBERT behind FastAPI + PyTorch FP16.
- **Track B (Open Generative LLM):** Zero-shot `Qwen2.5-3B-Instruct` served via **Ollama** (local developer ergonomics) vs. **vLLM** (continuous batching for production concurrency).

At concurrency levels `1, 4, 8, 16`:
- **DistilBERT (FastAPI):** `[TBD]` ms P99, `[TBD]` req/s, 100% label format compliance.
- **Ollama (`qwen2.5:3b`):** `[TBD]` ms P99, `[TBD]` req/s, `[TBD]`% format compliance.
- **vLLM (`Qwen/Qwen2.5-3B-Instruct`):** `[TBD]` ms P99, `[TBD]` req/s, `[TBD]`% format compliance.

## Takeaway: A Practical Decision Rule

- **Need speed, zero GPU cost, and ~88–90% accuracy?** Stick with leak-free TF-IDF + Logistic Regression.
- **Need higher accuracy on nuanced language at high throughput?** Fine-tune a small encoder (DistilBERT) and serve it with PyTorch/ONNX.
- **Need zero-shot flexibility, explanations, or multi-task classification without labeled training data?** Serve a 2B–4B open LLM (Qwen2.5 / Gemma-2 / Nemotron-Mini) with **Ollama** for local iteration and **vLLM / SGLang** for concurrent production traffic.

Full code, Colab notebook, and my open-model readiness checklist are on GitHub: `https://github.com/kofili98/Sentiment-Analysis`

---

## Optional LinkedIn Launch Summary

I expanded my IMDB sentiment analysis project to benchmark three tiers of open-source NLP on the exact same frozen 10,000-review test split:

1. **Classical ML:** Leak-free Python TF-IDF + Logistic Regression
2. **Fine-Tuned Open Encoder:** DistilBERT (PyTorch + Hugging Face Trainer, FP16 on a T4 GPU, multi-seed stability check)
3. **Open Generative LLM Serving:** Zero-shot Qwen2.5-3B-Instruct comparing **Ollama** (local dev) vs. **vLLM** (concurrent serving)

Key takeaway: `[Insert 1-sentence headline result, e.g., DistilBERT gained +X.X% accuracy over TF-IDF at Y GB VRAM, while vLLM cut P99 latency by Zx over Ollama at concurrency 16.]`

Along with the code and Colab notebook, I documented a **Model Readiness Checklist** and **Developer Friction Log** translating real setup/serving pain points into product requirements.

Repo + full write-up: `[GitHub Link]`
#OpenModels #PyTorch #HuggingFace #vLLM #Ollama #ProductManagement #AI
