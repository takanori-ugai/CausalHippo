# Experiments Guide

Run the commands in this guide from the repository root. SWO69 uses the committed 30-question subsets and a dedicated launcher. The general CausalHippo and graph comparison examples further below use the 300-question subsets.

## Reproducing SWO69

The plan lists 55 conditions of 30 questions each: 15 baseline comparisons (E0), 30 additional extraction-model comparisons (E1), and 10 LightRAG graph perturbations on MuSiQue (E2). To inspect the plan with Python 3.12, without contacting a model or writing results, run:

```bash
./run_experiment_swo69.sh all --plan
```

For inference, use JDK 21, a Python environment with `networkx pyarrow numpy scipy matplotlib`, and an Ollama endpoint providing `qwen3.8:27b`, `gemma4:e4b`, `llama3.2:3b`, and `nomic-embed-text`. The launcher uses Gradle to run the checked-out Kotlin code. The answer model is fixed to `qwen3.8:27b` throughout.

```bash
./run_experiment_swo69.sh all --run-dir eval_results/swo69_1130
```

To resume after an interruption, repeat the command with the same output directory and settings, including any `--limit`. A condition with a matching `completed.json` is reanalyzed from disk. A partially finished condition restarts from its first question. If the first run used the default timestamped directory, pass that directory explicitly when resuming.

To recompute metrics from a completed phase without contacting a model, use its original directory and sample limit. For example:

```bash
./run_experiment_swo69.sh e2 --analysis-only --run-dir eval_results/swo69_1130
```

See the [SWO69 reproduction guide](SWO69/RESTART.md) for model settings, phase dependencies, and result locations.

### SWO69 with the OpenAI API

Use `run_experiment_swo69_openai.sh` for the same datasets, 55 conditions, perturbations, and metrics with OpenAI models. Answers and Faithfulness judgments use `gpt-6-luna` in every condition, including when `LLM_MODEL` is set in the shell. The extraction tiers default to `gpt-5.4`, `gpt-5.4-mini`, and `gpt-5.4-nano`. Embeddings default to `text-embedding-3-small`.

```bash
# Inspect the matrix offline
./run_experiment_swo69_openai.sh all --plan

# Run using OPENAI_API_KEY from the environment
./run_experiment_swo69_openai.sh all --run-dir eval_results/swo69_openai_rerun
```

Repeat the second command to resume. Use a separate directory for each backend and model configuration. For offline reanalysis of completed phases, add `--analysis-only`. The [SWO69 reproduction guide](SWO69/RESTART.md) describes the model overrides and sampling settings.

## General experiment prerequisites

Use JDK 21 and Python 3.12. The four general-purpose shell runners below invoke `build/libs/causalrag-0.0.1-all.jar`. Build the JAR before the first run and rebuild it after Kotlin changes:

```bash
./gradlew shadowJar
```

The following example uses the OpenAI provider. Supply your own `OPENAI_API_KEY` in the environment. GraphRAG uses the OpenAI-compatible interface.

```bash
export LLM_PROVIDER=openai
export LLM_MODEL=gpt-5.4-mini
export EMBEDDING_MODEL=text-embedding-3-small
```

## Data Acquisition

**Note: Data preparation can be skipped as processed data is already stored in the `./data/` directory.**

### MuSiQue

Run the download script to fetch the MuSiQue v1.0 dataset:

```bash
(cd MuSiQue && bash download.sh)
```

This will extract the dataset files into the `MuSiQue/data/` directory.

### Causal QA

The Causal QA datasets are located in `eval/causal/*.csv`.

### Webis-CausalQA

If you have the Webis-CausalQA dataset, place the CSV files in `Webis/Webis-CausalQA-22-v-2.0/input/original_splits/`.

---

## 1) Dataset Preparation

We use preparation scripts to create the 300-question subsets used in the examples below and compute metadata (hop counts, lexical overlap) for evaluation.

### MuSiQue Preparation

```bash
python3 scripts/prepare_musique_experiment_data.py \
  --input MuSiQue/data/musique_ans_v1.0_dev.jsonl \
  --output-dir data/musique_experiment \
  --balanced-size 300 \
  --seed 42
```

Expected output: `data/musique_experiment/musique_dev_balanced_300.jsonl`

### Causal-Reasoning-QA Preparation

```bash
python3 scripts/prepare_causal_experiment_data.py \
  --input-glob 'eval/causal/*.csv' \
  --output-dir data/causal_experiment \
  --target-size 300 \
  --seed 42

# Ensure the default path for runners exists
cp data/causal_experiment/causal_qa_balanced.jsonl \
   data/causal_experiment/causal_qa_balanced_300.jsonl
```

Expected output: `data/causal_experiment/causal_qa_balanced_300.jsonl`

### Webis-CausalQA-22 Preparation

```bash
python3 scripts/prepare_webis_experiment_data.py \
  --input-glob 'Webis/Webis-CausalQA-22-v-2.0/input/original_splits/*_train_*.csv' \
  --output-dir data/webis_experiment \
  --balanced-size 300
```

Expected output: `data/webis_experiment/webis_train_balanced_300.jsonl`

---

## 2) Running Experiments

The four general-purpose runners evaluate the requested conditions and aggregate per-question results into CSV files. The shell default for generation is `gpt-5.4-mini`. Samples within a condition can run concurrently.

### A. MuSiQue Multi-Condition RAG (Table 2)

Evaluates standard and causal RAG approaches on the MuSiQue dataset.

```bash
./run_experiment.sh \
  --data data/musique_experiment/musique_dev_balanced_300.jsonl \
  --conditions causalrag_fixed,hipporag_graph,causalhippo_fixed,causalhippo_ablation_no_rerank \
  --top-k 5

# Unified adapters path
./run_experiment.sh \
  --data data/musique_experiment/musique_dev_balanced_300.jsonl \
  --conditions all \
  --top-k 5 \
  --use-unified-api
```

### B. Causal-Reasoning-QA Multi-Condition RAG (Table 3, 4)

Evaluates approaches on the original Causal-Reasoning-QA dataset.

```bash
./run_experiment_causal.sh \
  --data data/causal_experiment/causal_qa_balanced_300.jsonl \
  --conditions causalrag_fixed,hipporag_graph,causalhippo_fixed,causalhippo_ablation_no_rerank \
  --top-k 5

# Unified adapters path
./run_experiment_causal.sh \
  --data data/causal_experiment/causal_qa_balanced_300.jsonl \
  --conditions all \
  --top-k 5 \
  --use-unified-api
```

### C. Webis-CausalQA-22 Multi-Condition RAG (Table 1)

Evaluates approaches on the Webis-CausalQA-22 dataset.

```bash
./run_experiment.sh \
  --data data/webis_experiment/webis_train_balanced_300.jsonl \
  --conditions causalrag_fixed,hipporag_graph,causalhippo_fixed,causalhippo_ablation_no_rerank \
  --top-k 5

# Unified adapters path
./run_experiment.sh \
  --data data/webis_experiment/webis_train_balanced_300.jsonl \
  --conditions all \
  --top-k 5 \
  --use-unified-api
```

### D. Graph-based RAG Comparison (MuSiQue & Causal)

To reproduce Graph-based RAG baselines (LightRAG, PathRAG) as shown in the tables:

```bash
# For MuSiQue
./run_experiment_graph.sh \
  --data data/musique_experiment/musique_dev_balanced_300.jsonl \
  --config config/common_rag.json \
  --conditions all \
  --top-k 5 \
  --use-unified-api

# For Causal-Reasoning-QA
./run_experiment_causal_graph.sh \
  --data data/causal_experiment/causal_qa_balanced_300.jsonl \
  --config config/common_rag.json \
  --conditions all \
  --top-k 5 \
  --use-unified-api
```

## System mappings in the CausalHippo paper

For the results presented in the submitted paper, the following mappings between the system names in tables and the experiment `Condition ID` are used:

| Paper System Name | Condition ID |
| :--- | :--- |
| **CausalHippo** | `causalhippo_ablation_no_rerank` |
| **CausalHippo-Fixed** | `causalhippo_fixed` |
| **causalrag** | `causalrag_fixed` |
| **hipporag** | `hipporag_graph` |

---

## Condition IDs Reference

| Condition ID | Description | Runner(s) |
| :--- | :--- | :--- |
| `causalrag_fixed` | CausalRAG with fixed weights. (**causalrag** in paper) | RAG |
| `causalrag_adapt` | CausalRAG with dynamic weighting, two-pass adaptation, and confidence switching. | RAG |
| `hipporag_graph` | HippoRAG using Graph-based retrieval. (**hipporag** in paper) | RAG |
| `hipporag_dpr` | HippoRAG using DPR-based retrieval. | RAG |
| `causalhippo_fixed` | Hybrid CausalHippo (Fixed). (**CausalHippo-Fixed** in paper) | RAG |
| `causalhippo_adaptive` | Hybrid CausalHippo (Adaptive). | RAG |
| `causalhippo_ablation_no_rerank` | CausalHippoRAG without causal reranking. (**CausalHippo** in paper) | RAG |
| `lightrag` | LightRAG implementation. | Graph |
| `pathrag` | PathRAG implementation. | Graph |
| `graphrag` | Microsoft GraphRAG implementation. | Graph |
| `youturag` | YoutuRAG via `--use-unified-api`. | RAG, Graph |

For the general RAG runners, `--conditions all` includes YoutuRAG and requires `--use-unified-api`. For the graph runners, `all` selects LightRAG, PathRAG, and GraphRAG. Request `youturag` explicitly with the unified API to include it.

---

## 3) Evaluation Metrics

Experiments output detailed results in `eval_results/<experiment_name>_<timestamp>/`.

### Core Metrics

- **Exact Match (EM)**: Normalized prediction matches any gold answer.
- **F1 Score**: Token-level F1 between prediction and best gold answer.
- **BertScore**: Token similarity using multilingual MiniLM embeddings (precision, recall, F1). The scorer uses a GPU when available and otherwise uses the CPU. If every reference fails to score, the evaluator reports zeros and logs a warning on the first failure.

### Retrieval Metrics

- **Support Recall @K**: Recall of supporting passages in top-K.
- **Bridge Coverage @5**: 1.0 if all supporting passages are in top-5.
- **MRR @5**: Reciprocal rank of the first supporting passage.
- **nDCG @5**: Normalized Discounted Cumulative Gain.

### RAGAS Metrics

- **Faithfulness**: The general evaluators use a context-overlap heuristic. SWO69 uses an LLM to judge statements against the retrieved passages.
- **Response Groundedness**: Measures how well the response is grounded in retrieved passages.

### Latency & Efficiency

- **Index Latency**: Time spent indexing/reindexing (ms).
- **Query Latency**: Time spent retrieving + generating (ms).
- **Total Latency**: sum of the above.

### Causal-Specific Metrics

Available in `summary_label_aware_by_condition.csv` and `summary_by_condition_category.csv`.

- **Unknown Precision/Recall/F1**: Performance on detecting unanswerable/negative causal relations.
- **Label-Aware Means**: Metrics split by `label_true=true` and `label_true=false`.

---

## 4) Sensitivity Analysis (Figure 4)

We conduct a sensitivity analysis on the hyper-parameters $\alpha$ (`gatingPathCoef`: causal node weighting) and $\beta$ (`gatingCoverageCoef`: causal relationship strength weighting) to understand their impact on the `CausalHippo` performance.

### Summary of Results (Sample)

The following table summarizes the performance across different configurations from a historical 10-sample sweep:

| $\alpha$ | $\beta$ | F1 Score | Exact Match | Support Recall @5 | Avg Causal Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0.0 | 0.0 | **0.667** | **0.50** | 0.80 | 0.173 |
| 0.0 | 2.0 | 0.437 | 0.20 | 0.80 | 0.295 |
| 0.0 | 4.0 | 0.637 | 0.40 | 0.80 | 0.275 |
| 2.0 | 0.0 | 0.467 | 0.30 | 0.80 | 0.337 |
| 2.0 | 2.0 | 0.300 | 0.10 | 0.80 | 0.359 |
| 2.0 | 4.0 | 0.540 | 0.40 | 0.80 | 0.327 |
| 4.0 | 0.0 | 0.424 | 0.20 | 0.80 | 0.298 |
| 4.0 | 2.0 | 0.573 | 0.30 | 0.80 | 0.384 |
| 4.0 | 4.0 | 0.580 | 0.40 | 0.80 | 0.332 |

## 5) Quantifying Stability and Robustness

To evaluate how consistently the system performs across diverse scenarios, we define the following metrics.

- **Stability ($\sigma_{F1}$)**: Standard deviation of F1-scores across benchmarks (lower is better).
- **Floor ($Min_{F1}$)**: The minimum performance bound across benchmarks (higher is better).
- **Robustness ($CV_{F1}$)**: Coefficient of Variation of F1-scores across the 20 logical categories in *Causal-Reasoning-QA* (lower is better).
- **Rank ($Avg_{MRR}$)**: Average ordinal rank based on MRR@5 across benchmarks (lower is better).

#### Summary of Stability & Robustness

| System | Stability ($\sigma_{F1}$) ↓ | Floor ($Min_{F1}$) ↑ | Robustness ($CV_{F1}$) ↓ | Rank ($Avg_{MRR}$) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **CausalHippo** | **0.064** | 0.361 | 0.434 | 1.67 |
| **CausalHippo-Fixed** | 0.070 | **0.372** | 0.450 | **1.33** |
| **CausalHippo (no Ph3&4)** | 0.068 | 0.359 | **0.401** | 2.00 |
| **causalrag** | 0.075 | 0.350 | 0.488 | 3.00 |
| **hipporag** | 0.120 | 0.033 | 0.867 | 5.00 |

*Data derived from the ISWC submission manuscript (Section 6.1).*

---

## General runner options

- **Parallelism**: Use `--parallelism <n>` to control concurrent sample processing (default is 5 for RAG, 2 for Graph).
- **Output**: Per-question JSONL records are saved in the `per_question/` subdirectory of the experiment output.
- **Aggregation**: `scripts/aggregate_experiment_results.py` is called automatically unless `--skip-aggregate` is passed.

## Unified vs Legacy Parity Check

After running both legacy and unified experiments on the same dataset/conditions, compare per-question outputs:

```bash
python3 scripts/compare_unified_parity.py \
  --legacy-dir eval_results/multicondition_YYYYMMDD_HHMMSS \
  --unified-dir eval_results/multicondition_YYYYMMDD_HHMMSS_unified \
  --conditions all \
  --output-json eval_results/parity_report.json
```

Optional thresholded failure mode:

```bash
python3 scripts/compare_unified_parity.py \
  --legacy-dir eval_results/multicondition_legacy \
  --unified-dir eval_results/multicondition_unified \
  --max-mean-abs-diff 0.01 \
  --max-max-abs-diff 0.10 \
  --max-missing-ratio 0.0
```
