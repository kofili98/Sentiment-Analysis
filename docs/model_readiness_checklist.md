# Open-Model Readiness Checklist & Hardware Matrix

*Product Management artifact evaluating candidate open models for sentiment classification and developer reference workflows on accessible NVIDIA GPU hardware (T4 16 GB / L4 24 GB).*

## 1. Candidate Model Comparison Matrix

| Model | Family / Type | Parameters | License | Max Context | FP16 Weights VRAM (approx.) | 4-Bit Quantized VRAM (approx.) | Primary Serving Engines | Best-Fit Use Case |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **DistilBERT-base-uncased** | Encoder (BERT) | 66M | Apache 2.0 | 512 | ~0.25 GB | N/A (already tiny) | PyTorch / FastAPI, ONNX Runtime, TensorRT | High-throughput, low-latency binary classification after fine-tuning |
| **Qwen2.5-3B-Instruct** | Decoder LLM | 3.09B | Qwen Research / Apache 2.0 (check specific repo card) | 32K | ~6.2 GB | ~2.2 GB | vLLM, SGLang, Ollama, TensorRT-LLM | Zero-shot/few-shot classification, rationale generation, T4-friendly serving |
| **Gemma-2-2B-it** | Decoder LLM | 2.6B | Gemma Terms of Use | 8K | ~5.2 GB | ~1.8 GB | vLLM, SGLang, Ollama, TensorRT-LLM | Lightweight edge/local prototyping; requires HF gated-access token |
| **Nemotron-Mini-4B-Instruct** | Decoder LLM (NVIDIA) | 4B | NVIDIA Open Model License | 4K | ~8.0 GB | ~2.8 GB | vLLM, NIM, TensorRT-LLM, Ollama | Enterprise instruction following & structured outputs on single GPUs |

> **Hardware Note (NVIDIA T4 vs. L4/A100):** The free Google Colab T4 (Turing architecture, 16 GB VRAM) supports **FP16** (`fp16=True`) but does **not** have native **BF16** tensor cores. Model cards and sample notebooks targeting T4 users should explicitly guard `bf16` behind `torch.cuda.is_bf16_supported()`.

## 2. Model Launch & Enablement Readiness Checklist

Use this checklist before publishing a new open model sample notebook or reference deployment:

- [ ] **Licensing & Access Gating:** Verify whether the Hugging Face repo is ungated (e.g., DistilBERT, Qwen2.5) or requires a gated-access token (e.g., Gemma, Llama). Document `HF_TOKEN` setup in Step 1 of the quickstart.
- [ ] **Reproducible Baseline & Data Contract:** Freeze train/val/test split indices (`data/splits.json`) and verify zero preprocessing leakage (e.g., TF-IDF fit strictly on train).
- [ ] **Precision & Hardware Compatibility:** Validate `fp16` on T4 (16 GB) and `bf16` on Ampere+ (L4/A100), logging peak VRAM (`torch.cuda.max_memory_allocated()`).
- [ ] **Serving Engine Verification:** Confirm engine-model compatibility before writing docs (encoders -> PyTorch/ONNX/Triton; generative LLMs -> Ollama for local dev, vLLM/SGLang for concurrent GPU serving).
- [ ] **Structured Output Compliance:** For generative LLMs used in classification, measure label-format compliance rate (percentage of responses matching exact schema without conversational filler) and document constrained decoding / `max_tokens` settings.
- [ ] **Failure Mode & Error Audit:** Inspect at least 20–30 misclassifications, segment accuracy by input length (truncation check) and domain topic (LDA check), and state limits plainly in the README.
- [ ] **One-Command Reproducibility:** Pin dependency bounds in `requirements.txt`, fix random seeds across runs, and verify a clean-room run on a fresh Colab T4 runtime.
