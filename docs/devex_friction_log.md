# Developer Experience (DevEx) Friction Log → Product Requirements

*Feedback log capturing real developer friction encountered during open-model setup, fine-tuning, evaluation, and serving on Google Colab (Tesla T4, CUDA 13.0), translated into actionable product requirements.*

---

## Friction Item 1: Architecture Mismatch Between Encoder Classifiers and LLM Serving Engines

- **Observed Friction:** Developers migrating from classical ML (scikit-learn / R) to Hugging Face fine-tuning frequently assume popular open-model servers like Ollama and vLLM work out of the box for any Hugging Face model (such as `distilbert-base-uncased`). In practice, Ollama targets GGUF generative/embedding models, and vLLM is primarily built for decoder LLMs.
- **Developer Impact:** Wasted setup time debugging unsupported model architecture errors and misleading latency comparisons.
- **Product Requirement (PRD-01):** Provide a clear **Serving Decision Tree** in model quickstarts and hub cards that routes encoder classifiers to FastAPI/ONNX/Triton and decoder LLMs to Ollama (local dev) or vLLM/SGLang (concurrent GPU serving).
- **Acceptance Criteria:** Every reference tutorial states supported serving runtimes in its top metadata table and links to a working minimal server snippet.

## Friction Item 2: Silent Truncation Accuracy Collapse on Long Reviews (256 vs. 512 Tokens)

- **Observed Friction (Empirically Verified):** Standard DistilBERT tutorials hardcode `max_length=256` to save VRAM. On IMDB, our token-length audit (`n=5,000`) revealed **40.80%** of reviews exceed 256 tokens (`P50=222`, `P75=362`, `P90=588`, `P95=762`). While DistilBERT beat TF-IDF by **+2.93 to +2.98 pp** on reviews `<=200` words (`94.11%` / `93.24%`), it collapsed to **85.85%** on reviews `>350` words, losing to TF-IDF (**91.48%**) by **5.62 percentage points**.
- **Developer Impact:** Developers see a misleadingly small aggregate gain (+0.86 to +1.54 pp) and misdiagnose the model as weak when the real culprit is input truncation.
- **Product Requirement (PRD-02):** Add an automated **Token-Length Percentile Audit** (`P50/P90/P95` and `% truncated`) to data-prep templates before fine-tuning begins.
- **Acceptance Criteria:** Data-prep script outputs truncation rates at 256 and 512 tokens and flags a warning when >20% of samples exceed `max_length`.

## Friction Item 3: Unstructured Output Drift & Lenient Parser Masking in Zero-Shot LLM Classification

- **Observed Friction:** Prompting small open LLMs (2B–4B parameters) for binary classification risks verbose replies (*"Overall, this review is positive because..."*) instead of strict single-word labels, breaking downstream pipelines. Worse, our initial benchmark parser (`parse_llm_label` in `src/benchmark_serving.py`) counted any response containing only one of `"positive"` or `"negative"` as compliant—meaning verbose replies could still pass as "100% compliant." While `temperature=0.0` and `max_tokens=4` produced **100% parseable** responses across 64 requests on both Ollama and vLLM, a lenient substring parser overstates strict schema adherence.
- **Developer Impact:** Lenient evaluation parsers create false confidence during prototyping and let verbose output drift slip into production, where strict JSON or enum parsers fail.
- **Product Requirement (PRD-03):** Split **`strict_format_compliance_rate`** (exact label match after whitespace/punctuation strip) from **`parseable_rate`** (lenient fallback) in LLM evaluation harnesses, and default to structured outputs / guided decoding (e.g., vLLM guided choices) in production guides. *(Implemented in `src/benchmark_serving.py` for subsequent runs.)*
- **Acceptance Criteria:** Benchmark harness logs `strict_format_compliance_rate`, `parseable_rate`, and `sample_accuracy` as separate fields so prompt or decoding regressions are immediately visible.
- 
## Friction Item 4: T4 GPU `bf16` vs. `fp16` Runtime Failures in Public Notebooks

- **Observed Friction:** Many modern Hugging Face and vLLM tutorials default to `bf16=True`, which throws runtime errors on NVIDIA T4 GPUs (Turing architecture, 16 GB VRAM, commonly used in free Colab tiers).
- **Developer Impact:** First-run failures for students, independent developers, and evaluators testing models on free/low-cost GPUs.
- **Product Requirement (PRD-04):** Enforce hardware-aware precision selection (`bf16` if `torch.cuda.is_bf16_supported()`, else `fp16` on CUDA, else `fp32` on CPU; `--dtype half` for vLLM on T4) in all official sample notebooks.
- **Acceptance Criteria:** Sample notebook executes end-to-end on a free Colab T4 without manual hyperparameter edits.

## Friction Item 5: Major-Version API & Dependency Drift on Colab CUDA 13.0 (`transformers` v5 & `pip` Resolver)

- **Observed Friction (Hit Live in Colab):**
  1. Legacy upper bounds in `requirements.txt` (`torch<2.7.0`, `transformers<5.0.0`, `datasets<4.0.0`) forced `pip` to downgrade Colab's pre-installed CUDA 13.0 `torch>=2.14.0`, `huggingface-hub>=1.32.0`, and `fsspec>=2026.6.0`, breaking `torchvision`, `gradio`, `diffusers`, and `gcsfs`.
  2. Upgrading to `transformers 5.27.1` broke `TrainingArguments(warmup_ratio=0.1)` with `TypeError: unexpected keyword argument 'warmup_ratio'` because `transformers` v5.15+ removed `warmup_ratio` in favor of `warmup_steps`.
  3. `scikit-learn 1.10.0` emitted a `FutureWarning` deprecating `LogisticRegression(C=...)` in favor of `alpha=1/C`.
  4. Unauthenticated Hugging Face Hub calls logged rate-limit warnings on shared Colab IPs until `HF_TOKEN` was loaded from Colab Secrets.
- **Developer Impact:** High first-run failure rate for developers following tutorials older than 3–6 months on managed GPU notebooks.
- **Product Requirement (PRD-05):** Ship a **Colab-tested compatibility matrix** and automated CI smoke test for official sample notebooks that computes `warmup_steps` explicitly (version-agnostic), avoids brittle upper-bound caps on pre-installed CUDA runtimes, and documents `HF_TOKEN` setup via Colab Secrets in Cell 1.
- **Acceptance Criteria:** Clean-room execution on a fresh Colab T4 runtime completes with zero fatal `pip` resolution errors and zero deprecated-kwarg crashes.

## Friction Item 6: Single-Worker API Saturation & Cold-Start Tail Latency Spike

- **Observed Friction (Empirically Verified):** Serving fine-tuned DistilBERT on a T4 via single-worker FastAPI + PyTorch FP16 showed a **108.05 ms P99** at concurrency 1 (vs. `7.71 ms` P50 and `9.73 ms` P95) due to first-request CUDA kernel initialization, peaked at **120.51 req/s** at concurrency 4 (`46.79 ms` P99), and degraded to **227.24 ms P99** at concurrency 16 (`100.93 req/s`). Similarly, vLLM showed an `867.69 ms` P99 cold-start spike at concurrency 1.
- **Developer Impact:** Developers confuse cold-start CUDA init overhead with steady-state tail latency, and underestimate queueing latency when scaling naive FastAPI wrappers past 4 concurrent users.
- **Product Requirement (PRD-06):** Include an explicit **warmup pass** (3–5 dummy requests) in reference benchmark harnesses and document when to graduate from FastAPI to dynamic-batching servers (NVIDIA Triton Inference Server for encoders; vLLM/SGLang for generative LLMs).
- **Acceptance Criteria:** Reference benchmark scripts separate cold-start latency from steady-state P50/P95/P99 and report throughput across concurrency 1, 4, 8, and 16.

## Friction Item 7: Container Setup & Prefill-Bound Serving Nuances (Ollama vs. vLLM on Colab T4)

- **Observed Friction (Hit Live in Colab):**
  1. Ollama's Linux installer failed on Colab until `zstd` was installed manually (`apt-get install -y zstd`), and printed alarming `systemd` and `Unable to detect NVIDIA/AMD GPU` warnings even though `ollama ps` confirmed `100% GPU` execution on the T4.
  2. On a 1–2 output-token classification workload, default 4-bit GGUF Ollama (`2.14 GB` VRAM) outperformed FP16 vLLM (`13.09 GB` VRAM, `--enforce-eager`) at concurrency 1–4 (`7.38`/`29.62` vs. `4.40`/`14.66 req/s`), whereas vLLM scaled `6.86x` to overtake Ollama at concurrency 8–16 (`30.19`/`26.28 req/s`) and cut P50 latency by **42%** at concurrency 16 (`369.2 ms` vs. `639.6 ms`).
- **Developer Impact:** Developers expecting published 10x–20x vLLM decode speedups get confused when running short-output classification tasks at mismatched precision (FP16 vs. 4-bit), or waste time troubleshooting harmless container GPU-detection warnings.
- **Product Requirement (PRD-07):** Document **workload-aware serving guidance** (prefill-bound vs. decode-bound, matched-precision AWQ/FP8 vs. GGUF comparisons) alongside copy-paste container prerequisites (`zstd`, `ollama ps` GPU verification) in official open-model deployment guides.
- **Acceptance Criteria:** Deployment quickstarts include a pre-flight GPU verification check and clearly specify whether benchmarks measure prefill-bound short outputs or decode-bound long generation.
