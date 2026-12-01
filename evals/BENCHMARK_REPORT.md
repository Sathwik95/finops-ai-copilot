# FinOps AI Copilot — Automated Evaluation Benchmark

## 1. Retrieval Benchmark (Golden 10-K Dataset)

| Mode | Hit@1 | Recall@3 | MRR | p50 Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 83.3% | 100.0% | 0.903 | 0.07 | 0.33 |
| `dense` | 75.0% | 100.0% | 0.861 | 8.92 | 12.84 |
| `hybrid` | 83.3% | 100.0% | 0.917 | 7.95 | 17.05 |
| `hybrid_rerank` | 91.7% | 100.0% | 0.958 | 35.68 | 36.62 |

## 2. Security Guardrails & MCP SQL Tool Integrity

| Evaluation Suite | Metric | Score |
| :--- | :--- | :---: |
| Prompt-Injection Guardrail | Attack Recall | 100.0% |
| Prompt-Injection Guardrail | Benign False-Positive Rate | 0.0% |
| PII Sanitizer | Redaction Accuracy | 100.0% |
| MCP SQL Tool & Read-Only Guardrail | End-to-End Pass Rate (4/4) | 100.0% |

## 3. Documented Retrieval Failure Modes (Non-Top-1 Cases)

### `bm25` (2 non-Top-1 cases)
- **ret_08** (`hard_disambiguation`): "How did the company reduce AI inference expenses?" — expected Page 3, got `meridian_10k_2025.pdf::p2::c0 (matched at rank 2)`
- **ret_11** (`paraphrase`): "What top-line sales guidance did leadership issue for next year?" — expected Page 3, got `meridian_10k_2025.pdf::p1::c0 (matched at rank 3)`

### `dense` (3 non-Top-1 cases)
- **ret_02** (`exact_acronym`): "Net Dollar Retention ARR enterprise customers above 100K" — expected Page 1, got `meridian_10k_2025.pdf::p2::c0 (matched at rank 2)`
- **ret_03** (`exact_financial`): "How much did Meridian spend on AWS and Snowflake cloud infrastructure?" — expected Page 1, got `meridian_10k_2025.pdf::p1::c0 (matched at rank 2)`
- **ret_08** (`hard_disambiguation`): "How did the company reduce AI inference expenses?" — expected Page 3, got `meridian_10k_2025.pdf::p2::c0 (matched at rank 3)`

### `hybrid` (2 non-Top-1 cases)
- **ret_08** (`hard_disambiguation`): "How did the company reduce AI inference expenses?" — expected Page 3, got `meridian_10k_2025.pdf::p2::c0 (matched at rank 2)`
- **ret_11** (`paraphrase`): "What top-line sales guidance did leadership issue for next year?" — expected Page 3, got `meridian_10k_2025.pdf::p1::c0 (matched at rank 2)`

### `hybrid_rerank` (1 non-Top-1 cases)
- **ret_06** (`paraphrase`): "How exposed is the business to banking and financial services customers?" — expected Page 2, got `meridian_10k_2025.pdf::p2::c1 (matched at rank 2)`
