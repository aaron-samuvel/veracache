# VeraCache: Measured Results

All numbers below come from the files in `results/`, produced by the scripts in `scripts/` on
**4 Dec 2026** on an 8-core x86 CPU VM with 15 GB RAM and **no GPU** (Debian 13, Python 3.13).
Software: PostgreSQL 17.12 + pgvector 0.8.0, Ollama 0.40.21, embeddings `sentence-transformers/all-MiniLM-L6-v2`
(384-d, ONNX via fastembed), LLM `llama3.2:1b` (Q8, 1.3 GB).

## 1. Methodology

**Cache decision.** For prompt q with embedding e(q), the proxy first tries an exact match (SHA-256 of the normalised prompt).
It then retrieves the top-3 cached prompts by cosine similarity (pgvector HNSW, `vector_cosine_ops`) within the same
scope (model + system prompt + conversation history). It serves the first candidate with similarity ≥ τ that passes the guards.
Time-sensitive prompts (*today, latest, weather, price…*) are never served from or written to the cache. Entries expire after a TTL (24 h by default).

**Error definition.** The error rate is the fraction of **all requests** that receive a cached answer belonging to a different intent
(the per-request error used by vCache). We also report the stricter *false-hit rate among served hits*.

**Calibration.** Given calibration samples (sᵢ, yᵢ), where s is the similarity to the best candidate and y says whether the intent matches,
we scan τ from 0.995 down to 0.50 in steps of 0.005. At each τ we compute the one-sided 95 % Clopper-Pearson upper bound
U(τ) on the error, and we stop at the first τ with U(τ) > ε (fixed-sequence testing, as in Learn-then-Test). The last τ that
passed is returned. If none passes, τ = 1.0, so only exact repeats are served. This is the fail-safe case.

**Guards.** v1 (designed before any evaluation): vetoes on a number-set mismatch, an entity substitution and a negation mismatch.
v2 (added **after** error analysis of the workload test stream): antonym pairs (ascending/descending, largest/smallest…) and
reversed order of shared entities (*Fahrenheit→Celsius* vs *Celsius→Fahrenheit*). Both are reported separately.

## 2. Datasets

| Dataset | Source | Size used | Same / different intent |
|---|---|---|---|
| QQP | `nyu-mll/glue` qqp, validation (random sample, seed 7) | 10,000 pairs | 3,709 / 6,291 |
| PAWS | `google-research-datasets/paws` labeled_final, test | 8,000 pairs | 3,536 / 4,464 |
| MRPC | `nyu-mll/glue` mrpc, test | 1,725 pairs | 1,147 / 578 |
| Workload (synthetic) | `scripts/workload_spec.py`: 37 families × 2 near-miss intents, 3-4 paraphrases each, plus 8 time-sensitive prompts | 433 requests (240 unique). Calibration half 222, **test half 211** | 926 labelled pairs (252 / 674) |

Each workload family holds two intents that look alike but need different answers (Python vs Java, 5 km vs 50 km,
ascending vs descending, France vs Germany…). Requests repeat one to three times, and the order is shuffled. Even-numbered families
are used for calibration and odd-numbered families for testing.

## 3. Pair-level calibration study (50 random 50/50 calibrate/test splits)

Guards on (v2), Clopper-Pearson 95 %, per-request error:

| Dataset | ε | Chosen τ (mean) | Test hit rate | Test error, mean | Test error, p95 | Splits with test error > ε |
|---|---|---|---|---|---|---|
| QQP | 1 % | 0.954 | 7.1 % | 0.73 % | 0.97 % | 2 % |
| QQP | 2 % | 0.929 | 11.7 % | 1.64 % | 2.00 % | 4 % |
| QQP | 5 % | 0.876 | 21.9 % | 4.45 % | 5.17 % | 16 % |
| MRPC | 2 % | 0.907 | 13.5 % | 1.25 % | 2.28 % | 12 % |
| PAWS | 1 % / 2 % | 1.0 (infeasible) | 0.2 % | 0.04 % | 0.08 % | 0 % |
| PAWS | 5 % | 0.995 | 11.2 % | 2.03 % | 2.28 % | 0 % |

Findings:
- On QQP and MRPC the mean held-out error stays **below every budget**. The share of splits above ε (2–16 %) exceeds the nominal δ = 5 % in some cells.
  This happens partly because the held-out half is itself a finite sample (about 5,000 pairs), so its error scatters around the true rate. It is reported as measured and not tuned away.
- **PAWS** (word-swap adversarial pairs) shows that MiniLM embeddings alone cannot separate meaning-changing swaps:
  mean cosine 0.973 for paraphrases vs 0.961 for non-paraphrases. Without v2 guards the 1/2/5 % budgets are infeasible, and the calibrator falls back to τ = 1.0
  instead of serving wrong answers. With v2 guards, which were *not* designed on PAWS, the 5 % budget becomes feasible (11.2 % hits, 2.03 % error, 0 violations).
- The guards cost recall. On QQP, v2 vetoes 16.4 % of true duplicates and 41.5 % of non-duplicates. On MRPC, number-rich news sentences make v1 veto 44.6 % of positives.
- With the stricter false-hit-among-hits definition, QQP never goes below about 6 % even at τ = 0.98, partly because of label noise in QQP.

## 4. Strategy comparison on the held-out workload (211 requests)

| Strategy | τ | Hit rate | Wrong answers | Wrong / request | Wrong among hits | LLM calls | Est. $ saved* |
|---|---|---|---|---|---|---|---|
| No cache | – | 0 % | 0 | 0 % | – | 211 | 0 |
| Exact match | – | 44.6 % | 0 | 0 % | 0 % | 117 | 0.0065 |
| Fixed semantic 0.80 (no guards) | 0.80 | 73.9 % | 28 | 13.3 % | 17.9 % | 55 | 0.0106 |
| Fixed semantic 0.90 (no guards) | 0.90 | 56.9 % | 7 | 3.3 % | 5.8 % | 91 | 0.0080 |
| **VeraCache ε=1 %** (QQP-calibrated, v2 guards) | 0.955 | 42.7 % | 0 | 0 % | 0 % | 121 | 0.0062 |
| **VeraCache ε=2 %** | 0.930 | 46.9 % | 0 | 0 % | 0 % | 112 | 0.0067 |
| **VeraCache ε=5 %** | 0.875 | 53.6 % | 0 | 0 % | 0 % | 98 | 0.0075 |
| Ablation ε=1 %, no guards | 0.960 | 47.9 % | 5 | 2.4 % | 5.0 % | 110 | 0.0070 |
| Ablation ε=2 %, no guards | 0.940 | 51.2 % | 6 | 2.8 % | 5.6 % | 103 | 0.0075 |
| Ablation ε=2 %, v1 guards only | 0.930 | 49.3 % | 6 | 2.8 % | 5.8 % | 107 | 0.0070 |
| Ablation ε=5 %, v1 guards only | 0.875 | 56.4 % | 9 | 4.3 % | 7.6 % | 92 | 0.0079 |
| Workload-calibrated ε=5 % (114 calibration samples) | 0.865 | 55.5 % | 0 | 0 % | 0 % | 94 | 0.0077 |

\*Tokens are the **measured** llama3.2:1b prompt and completion tokens of the answers that were reused. The price is an **assumed example** of
US$0.15 per 1M input tokens and US$0.60 per 1M output tokens (a small hosted model's list price). It only illustrates scale. Local Ollama costs nothing per token.

Findings:
- Fixed thresholds trade wrong answers for hits: 0.80 gives a 13.3 % wrong-answer rate, and even 0.90 gives 3.3 %.
- Under **domain shift** (calibrated on QQP, tested on the workload), thresholds without guards, or with v1 guards only, **exceeded the 1 % and 2 % budgets**
  (2.4–2.8 % wrong). The failures were direction and antonym errors (*100 F in C* ← *100 C in F*, cosine 0.926–0.996, and
  *sort descending* ← *sort ascending*). After v2 guards, no wrong answers were served at any budget. Because v2 was designed on these errors, this result is optimistic.
- VeraCache's hit rate is slightly below exact match at ε=1 % (42.7 % vs 44.6 %) because time-sensitive prompts are deliberately never cached.
  An exact cache served 8 stale repeats of prompts such as *weather today*, which count as correct by intent here but are wrong in practice.
- Per-category calibration had too few samples (13–37 per category) to reach any budget with 95 % confidence and fell back to exact-only. This is a data-size limitation.

## 5. Live end-to-end benchmark (proxy + pgvector + Ollama, ε = 2 %)

The same 211 held-out requests were sent sequentially through the running proxy: first with `X-VeraCache-Bypass` (no cache), then with the cache
cleared and ε = 2 %, using max_tokens = 128 and temperature = 0.

| Metric | No cache | VeraCache ε=2 % |
|---|---|---|
| Hit rate | 0 % | 46.9 % (79 exact + 20 semantic) |
| Wrong cached answers | – | 0 |
| Bypassed (time-sensitive) | – | 16 |
| Latency p50 / p95, all requests | 2,803 / 4,732 ms | 704 / 4,035 ms |
| Latency p50 / p95, cache hits | – | **17.6 / 39.6 ms** |
| Latency p50 / p95, misses | 2,803 / 4,732 ms | 2,909 / 4,126 ms |
| Total wall time | 611.7 s | 319.0 s (**−47.9 %**) |
| LLM tokens processed | 29,263 | 15,666 (**−46.5 %**) |

A cache hit is about **160× faster** than the median LLM call (17.6 ms vs 2,803 ms). The extra cost on a miss (embedding plus vector search) is small
next to generation. The live run matched the offline simulation exactly (46.9 % hits, 0 wrong).

Charts: `results/charts/latency_distribution.png`, `threshold_qqp.png`, `threshold_workload_stream.png`,
`strategies_workload.png`, `threshold_paws.png`, `threshold_mrpc.png`, `threshold_workload_pairs.png`.

## 6. Limitations

1. The statistical guarantee assumes calibration data and live traffic come from the same distribution. Our own domain-shift result shows this assumption matters.
2. The v2 guards were developed using the workload test errors, so the workload results for v2 are optimistic. PAWS is the independent check.
3. The workload is synthetic, hand-written by the author and small (211 test requests). Correctness is judged from intent labels, not by grading LLM output.
4. Only one embedding model (MiniLM-L6) and one LLM were measured. `nomic-embed-text` is supported but was **not** evaluated here.
5. Latency was measured sequentially on one CPU VM. Concurrency and throughput were not studied, and laptop numbers will differ.
6. Streaming responses are not cached.

## 7. Substitutions and notes

- The GLUE datasets had to be loaded from `nyu-mll/glue`, because the legacy `glue` id no longer resolves.
- `ollama pull` failed in this VM's network ("redirect target not allowed … non-public"). The same registry blobs were fetched with
  `scripts/ollama_manual_pull.sh` (curl + sha256 check).
- PostgreSQL + pgvector were installed natively from Debian packages (`postgresql-17`, `postgresql-17-pgvector`) instead of Docker.
