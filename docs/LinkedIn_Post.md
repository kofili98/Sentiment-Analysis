## LinkedIn Launch Summary

I expanded my IMDB sentiment analysis project into a 3-tier open-model benchmark on a frozen 10,000-review test split and a single Tesla T4 GPU (16 GB GDDR6 / 15.0 GiB usable, CUDA 13.0):

1. **Leak-free TF-IDF + Logistic Regression:** 90.49% accuracy, 0.9652 ROC-AUC, 24s CPU train time (1.15 ms P50).
2. **Fine-tuned DistilBERT (PyTorch + HF Trainer, FP16):** 91.69% 2-seed avg accuracy, 1.68 GB VRAM (~12.5 min/run), **120.5 req/s** peak via FastAPI.
3. **Zero-shot Qwen2.5-3B (Ollama vs. vLLM on the same T4):** ~91%–92% zero-shot accuracy (58–59/64, statistically comparable to DistilBERT's 57/64 on the 64-review serving slice) with **100% parseable** outputs and zero training.

Two findings I didn't expect until I measured them:
- **The 256-token truncation trap:** 40.8% of IMDB reviews exceed 256 tokens. DistilBERT beat TF-IDF by **+3.0 pp** on reviews ≤200 words (93–94%), then dropped to 85.85% on reviews >350 words, losing to TF-IDF (91.48%) by **5.62 pp**.
- **Prefill-bound serving nuance:** Because classification outputs 1–2 tokens, 4-bit Ollama (`2.14 GB` VRAM) beat FP16 vLLM (`13.09 GB`) at concurrency 1–4, while vLLM scaled **6.86x** to edge out Ollama at concurrency 8–16 and cut median P50 latency by **42%** at concurrency 16 (`369 ms` vs. `640 ms`).

Repo, executed Colab notebook, Open-Model Readiness Checklist, and DevEx Friction Log: `https://github.com/kofili98/Sentiment-Analysis`
#OpenModels #PyTorch #HuggingFace #vLLM #Ollama #ProductManagement #AI