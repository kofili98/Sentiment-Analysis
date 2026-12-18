# Developer Experience (DevEx) Friction Log → Product Requirements

*Structured PM feedback log capturing recurring developer friction during open-model fine-tuning, evaluation, and serving, translated into actionable product requirements.*

---

## Friction Item 1: Architecture Mismatch Between Encoder Classifiers and LLM Serving Engines

- **Observed Friction:** Developers migrating from classical ML (scikit-learn / R) to Hugging Face fine-tuning frequently assume popular open-model servers like Ollama and vLLM work out of the box for any Hugging Face model (such as `distilbert-base-uncased`). In practice, Ollama targets GGUF generative/embedding models, and vLLM is primarily built for decoder LLMs (with limited pooling/classification coverage).
- **Developer Impact:** Wasted setup time debugging unsupported model architecture errors and misleading latency comparisons.
- **Product Requirement (PRD-01):** Provide a clear **Serving Decision Tree** in model quickstarts and hub cards that routes encoder classifiers to FastAPI/ONNX/Triton and decoder LLMs to Ollama (local dev) or vLLM/SGLang (concurrent GPU serving).
- **Acceptance Criteria:** Every reference tutorial states supported serving runtimes in its top metadata table and links to a working minimal server snippet.

## Friction Item 2: Silent Truncation Accuracy Loss on Long Reviews (256 vs. 512 Tokens)

- **Observed Friction:** Standard DistilBERT tutorials hardcode `max_length=256` to save VRAM. On IMDB, a substantial share of reviews exceed 256 subword tokens, cutting off the concluding paragraph where reviewers often state their final verdict.
- **Developer Impact:** Unexplained accuracy ceiling on long inputs and biased error patterns.
- **Product Requirement (PRD-02):** Add an automated **Token-Length Percentile Audit** (`P50/P90/P95` and `% truncated`) to data-prep templates before fine-tuning begins.
- **Acceptance Criteria:** Data-prep script outputs truncation rates at 256 and 512 tokens and flags a warning when >20% of samples exceed `max_length`.

## Friction Item 3: Unstructured Output Drift in Zero-Shot Generative LLM Classification

- **Observed Friction:** Prompting small open LLMs (2B–4B parameters) for binary classification often yields verbose replies (*"Overall, this review is positive because..."*) instead of strict labels, breaking downstream pipelines.
- **Developer Impact:** Fragile regex post-processing and silent parse failures during evaluation.
- **Product Requirement (PRD-03):** Standardize **Format Compliance Rate** as a first-class metric alongside Accuracy and Latency in LLM evaluation harnesses, and default to structured outputs / guided decoding (e.g., vLLM guided choices) in production guides.
- **Acceptance Criteria:** Benchmark harness logs `format_compliance_rate` separately from `sample_accuracy` so prompt or decoding regressions are immediately visible.

## Friction Item 4: T4 GPU `bf16` vs. `fp16` Runtime Failures in Public Notebooks

- **Observed Friction:** Many modern Hugging Face and vLLM tutorials default to `bf16=True`, which throws runtime errors on NVIDIA T4 GPUs (Turing architecture, commonly used in free Colab tiers).
- **Developer Impact:** First-run failures for students, independent developers, and evaluators testing models on free/low-cost GPUs.
- **Product Requirement (PRD-04):** Enforce hardware-aware precision selection (`bf16` if `torch.cuda.is_bf16_supported()`, else `fp16` on CUDA, else `fp32` on CPU) in all official sample notebooks.
- **Acceptance Criteria:** Sample notebook executes end-to-end on a free Colab T4 without manual hyperparameter edits.
