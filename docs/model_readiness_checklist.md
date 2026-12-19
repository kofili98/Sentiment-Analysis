# Open-Model Readiness Checklist & Hardware Matrix

*Product Management artifact evaluating candidate open models for sentiment classification and developer reference workflows on accessible NVIDIA GPU hardware (Tesla T4: 16 GB GDDR6 / 15.0 GiB usable with ECC; L4: 24 GB).*

## 1. Candidate Model Comparison Matrix

| Model | Family / Type | Parameters | Verified License | Commercial Use | Max Context | FP16 Weights VRAM (approx.) | 4-Bit Quantized VRAM (approx.) | Primary Serving Engines | Best-Fit Use Case |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **DistilBERT-base-uncased** | Encoder (BERT) | 66M | Apache 2.0 | Yes | 512 | ~0.25 GB | N/A (already tiny) | PyTorch / FastAPI, ONNX Runtime, TensorRT | High-throughput, low-latency binary classification after fine-tuning |
| **Qwen2.5-3B-Instruct** | Decoder LLM | 3.09B | Qwen Research License (`qwen-research`) | **No** (research / non-commercial only) | 32K | ~6.2 GB | ~2.2 GB | vLLM, SGLang, Ollama, TensorRT-LLM | Benchmarking & non-commercial prototyping only; swap to `Qwen2.5-1.5B-Instruct` or `Qwen2.5-7B-Instruct` (Apache 2.0) for production |
| **Gemma-2-2B-it** | Decoder LLM | 2.6B | Gemma Terms of Use | Yes (with use-policy terms) | 8K | ~5.2 GB | ~1.8 GB | vLLM, SGLang, Ollama, TensorRT-LLM | Lightweight edge/local prototyping; requires HF gated-access token |
| **Nemotron-Mini-4B-Instruct** | Decoder LLM (NVIDIA) | 4B | NVIDIA Open Model License | Yes (commercially permissive) | 4K | ~8.0 GB | ~2.8 GB | vLLM, NIM, TensorRT-LLM, Ollama | Enterprise instruction following & structured outputs on single GPUs |

> **Launch-Readiness License Finding (Why Checkpoint-Level Audits Matter):** License terms can vary *within the same model family* by parameter size. While `Qwen2.5-1.5B-Instruct` and `Qwen2.5-7B-Instruct` ship under **Apache 2.0**, `Qwen/Qwen2.5-3B-Instruct` ships under the non-commercial **Qwen Research License** (`qwen-research`). For this benchmark repository (research/evaluation), `Qwen2.5-3B-Instruct` is compliant; for any commercial production launch, the launch-readiness gate blocks `Qwen2.5-3B-Instruct` and routes teams to an Apache 2.0 (`Qwen2.5-1.5B/7B`, `DistilBERT`) or NVIDIA Open Model License (`Nemotron-Mini-4B-Instruct`) checkpoint.

> **Hardware Note (NVIDIA T4 vs. L4/A100):** The free Google Colab Tesla T4 (Turing architecture, **16 GB physical GDDR6 / 15,360 MiB [15.0 GiB] usable** in `nvidia-smi` when ECC is enabled) supports **FP16** (`fp16=True`) but does **not** have native **BF16** tensor cores. Model cards and sample notebooks targeting T4 users should explicitly guard `bf16` behind `torch.cuda.is_bf16_supported()`.

## 2. Model Launch & Enablement Readiness Checklist

Use this checklist before publishing a new open model sample notebook or reference deployment:

- [ ] **Checkpoint-Level Licensing & Access Gating:** Verify the exact `LICENSE` file on the target parameter-size Hugging Face repo card (never assume family-wide Apache 2.0) and confirm whether the repo is ungated or requires a gated-access token (`HF_TOKEN`).
- [ ] **Reproducible Baseline & Data Contract:** Freeze train/val/test split indices (`data/splits.json`) and verify zero preprocessing leakage (e.g., TF-IDF fit strictly on train).
- [ ] **Precision & Hardware Compatibility:** Validate `fp16` on T4 (16 GB GDDR6 / 15.0 GiB usable) and `bf16` on Ampere+ (L4/A100), logging peak VRAM (`torch.cuda.max_memory_allocated()`).
- [ ] **Serving Engine Verification:** Confirm engine-model compatibility before writing docs (encoders -> PyTorch/ONNX/Triton; generative LLMs -> Ollama for local dev, vLLM/SGLang for concurrent GPU serving).
- [ ] **Strict Structured Output Compliance:** For generative LLMs used in classification, log **strict single-word format compliance** separately from **lenient parseability** so regex fallbacks never mask verbose drift, and document constrained decoding / `max_tokens` settings.
- [ ] **Statistically Powered Evaluation & Error Audit:** Evaluate accuracy on a sufficiently powered sample (`n >= 500` for ~±2.6 pp 95% CI, or the full 10k test set), inspect 20–30 misclassifications, segment by input length and topic, and state limits plainly in the README.
- [ ] **One-Command Reproducibility:** Pin dependency bounds in `requirements.txt`, fix random seeds across runs, and verify a clean-room run on a fresh Colab T4 runtime.
