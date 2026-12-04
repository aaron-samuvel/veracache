# Research notes: what VeraCache borrows, and what changed in v0.2

This page summarises the published work and open-source tools that informed VeraCache's design, and which
ideas were tried for v0.2. Every link was checked when this page was written (December 2026).

## 1. Semantic caching for LLMs

| Work | What it does | What we took from it |
|---|---|---|
| **GPTCache** (Zilliz, open source) — <https://github.com/zilliztech/GPTCache> | The first widely used semantic cache library: embed the prompt, ANN search, similarity threshold, pluggable stores. | The basic architecture (embed → vector search → threshold), and an example of how a *fixed* threshold trades hits for wrong answers. |
| **GPT Semantic Cache** — S. Regmi, C. P. Pun, 2024, [arXiv:2411.05276](https://arxiv.org/abs/2411.05276) | Redis + HNSW, cosine ≥ 0.8. Reports 61.6–68.8 % hit rates and > 97 % positive hits on four query categories. | TTLs and per-dimension partitioning. Our v0.1 study showed that a fixed 0.80 threshold produced 13.3 % wrong answers on our workload, so we calibrate instead. |
| **MeanCache** — W. Gill et al., 2024, [arXiv:2403.02694](https://arxiv.org/abs/2403.02694) | User-side cache; stores the **context chain** of each query so contextual follow-ups do not hit standalone entries. | Our cache scope includes the system prompt and full conversation history (plus tenant and model), so a follow-up never reuses an unrelated answer. |
| **vCache: Verified Semantic Prompt Caching** — L. G. Schroeder et al., ICLR 2026, [arXiv:2502.03771](https://arxiv.org/abs/2502.03771), code <https://github.com/vcache-project/vCache> | Defines the user guarantee as P(correct response) ≥ 1 − δ per request and learns a separate threshold **per cached embedding** online, by occasionally calling the LLM to label uncertain hits. | Our error definition (wrong answers / all requests) and the idea of a user-chosen error budget. We calibrate offline with an exact binomial bound instead of online exploration, because local CPU models make "explore" calls expensive and our evaluation must be reproducible. Per-entry online thresholds are listed as future work. |
| **LangCache-Embed** — W. Gill et al. (Redis), 2025, [arXiv:2504.02268](https://arxiv.org/abs/2504.02268); models <https://huggingface.co/redis/langcache-embed-v1>, <https://huggingface.co/redis/langcache-embed-v3-small> | Fine-tunes compact embedding models specifically for cache-hit decisions (online contrastive loss, synthetic hard negatives). | Confirms that the embedding/scoring model, not the vector index, limits precision. v3-small is a fine-tuned all-MiniLM-L6-v2 (384-d), i.e. a drop-in for our default; it ships only PyTorch weights, so it was **not** evaluated here (we keep the runtime free of PyTorch). |
| **Closing the Operational Gap in Semantic Caching** — A. Baral et al. (NYU/Redis), EMNLP 2026 Industry, [arXiv:2606.19719](https://arxiv.org/abs/2606.19719) | Shows that offline PR-AUC is a poor guide for caches operated at a fixed threshold; proposes precision vs cache-hit-ratio curves. Finds that rerankers did *not* beat their (fine-tuned) retriever at deployment. | We evaluate at the *operating point* (hit rate and wrong answers at a calibrated threshold on a held-out stream), not by AUC. Their negative reranker result is why we report the v0.2 verifier against v0.1 on the same held-out stream instead of assuming it helps. |
| **When Semantic Caches Lie: False Hits, Downstream Cost, and Calibration** — S. Patel, 2025, [PDF](https://www.sunnypatel.net/semantic-cache-reliability-sunny-patel.pdf) | Measures false-hit rates of six embedding models; on adversarial near-duplicates even a cross-encoder fails (PR-AUC 0.51). | Motivation for keeping lexical guards (numbers, entities, negation, antonyms, direction) *in front of* any learned scorer. |
| **Cliffs and Slopes: Structural Failure Modes and Testing of Semantic Caches** — IEEE Access 2026, [doi:10.1109/ACCESS.2026.3754271](https://doi.org/10.1109/access.2026.3754271) | Distinguishes "cliff" failures (one changed token flips the answer) from "slope" failures; a cross-encoder verifier removes more cliff-type false hits. | Our guards target cliff failures (5 km vs 50 km, ascending vs descending); the verifier targets paraphrase-level errors. |
| **CacheEval** (Bud Ecosystem) — <https://github.com/BudEcosystem/CacheEval> | Benchmark harness; reports that adding an ONNX cross-encoder evaluator cut false hits (68.2 % → 28.0 %) at a recall and latency cost. | Independent evidence that a cross-encoder verifier is worth testing, and that its latency must be measured. |

## 2. Statistical calibration

- **Clopper-Pearson interval** — C. J. Clopper, E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial", *Biometrika* 26(4), 1934, [doi:10.1093/biomet/26.4.404](https://doi.org/10.1093/biomet/26.4.404). Exact one-sided upper bound on a binomial error rate; we use it at 95 %.
- **Learn then Test** — A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei, 2021, [arXiv:2110.01052](https://arxiv.org/abs/2110.01052). Fixed-sequence multiple testing over a threshold grid: scanning from strict to loose and stopping at the first failure keeps the family-wise guarantee. This is exactly how `calibrate()` scans τ.

## 3. Scoring models

- **Sentence-BERT** — N. Reimers, I. Gurevych, EMNLP 2019, [arXiv:1908.10084](https://arxiv.org/abs/1908.10084). Bi-encoder embeddings (we use `sentence-transformers/all-MiniLM-L6-v2` via fastembed/ONNX).
- **Cross-encoder `cross-encoder/quora-distilroberta-base`** — <https://huggingface.co/cross-encoder/quora-distilroberta-base> (Apache-2.0). Reads both questions jointly and outputs P(duplicate); trained on Quora Question Pairs. An official int8 ONNX export (83 MB) is published in the same repository, so it runs with onnxruntime only.
- **pgvector** — <https://github.com/pgvector/pgvector>. HNSW index with cosine distance; `hnsw.iterative_scan` (0.8+) keeps filtered (per-namespace) searches from returning too few rows.

## 4. What we tried for v0.2 and why

Ceiling analysis: on the held-out workload stream (211 requests) an oracle that always reuses an earlier answer with the same intent (and never caches time-sensitive prompts) would serve **159 requests (75.4 %)**. v0.1 at ε = 2 % served 46.9 %, so most of the gap is *missed* paraphrases, not errors.

| Idea | Source | Outcome |
|---|---|---|
| Two-stage decision: cosine retrieval (floor 0.70, fixed in advance) → guards → cross-encoder P(same) compared with a Clopper-Pearson-calibrated threshold | GPTCache evaluators, CacheEval, Baral et al. | **Adopted** (optional, `VERIFIER=cross-encoder`). Measured results in [RESULTS.md](../RESULTS.md#v02-cross-encoder-verifier). |
| Swap the embedding model for LangCache-Embed v3-small | Gill et al. 2025 | Not evaluated: PyTorch-only weights; the runtime is kept PyTorch-free for 8 GB laptops. |
| Per-entry online thresholds | vCache | Future work: needs online correctness labels (extra LLM calls), which conflicts with reproducible offline evaluation. |
| More hand-written guard rules for the remaining errors | — | Rejected: rules written after seeing test errors would overfit the test stream (v0.1's v2 guards are already disclosed as post-hoc). |

Calibration source matters: the cross-encoder was trained on Quora data, and our calibration set is GLUE QQP validation, which comes from the same Quora release. Its scores on QQP may therefore be over-confident, which would make the QQP-calibrated threshold too permissive. The held-out workload (hand-written, never seen by either model) is the independent check, and RESULTS.md also reports thresholds calibrated on MRPC and PAWS.
