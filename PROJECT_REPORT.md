# Semantic Code Search

**NLP Project Report · JavaScript / TypeScript function retrieval**

## 1. Problem and objective

Developers often know what a function should do but not its name. Keyword search can fail when a natural-language description uses different words from the code.

Our goal is to retrieve existing functions by meaning. For example, a search for `find a user by id` should return `findUserById()` and its source location.

We train a Transformer from scratch, compare it with TF-IDF, and then improve retrieval without further training. On a new 1,000-query test subset, the final system achieves **MRR 0.6320 vs 0.5963 for TF-IDF** (+6.0%).

## 2. Dataset and preprocessing

We use the JavaScript configuration of [CodeSearchNet](https://huggingface.co/datasets/code-search-net/code_search_net). Each sample contains a documentation query and its corresponding function (one labelled relevant result).

| Split | Pairs | Repositories | Invalid removed | Duplicates removed |
| --- | ---: | ---: | ---: | ---: |
| Train | 100,000 | 13,627 | 16,037 | 4,978 |
| Validation | 1,000 | 93 | 159 | 73 |
| Test | 1,000 | 146 | 210 | 145 |

We preserve the official splits, clean documentation and code, remove invalid samples and normalized duplicates, and exclude repositories seen in earlier splits. Semantic clones may still remain. The training subsets (10k, 30k, 100k) are nested.

### Tokenization

A shared byte-level BPE tokenizer is trained on 5,000 training pairs only. Vocabulary: 8,000 tokens.

`Raw text → Cleaning → BPE → Token IDs + attention mask → Transformer`

Sequences use `[CLS]` and `[SEP]`, with dynamic padding. Query length is limited to 64 tokens and code length to 256 tokens. 

| Split | Queries truncated | Functions truncated |
| --- | ---: | ---: |
| Train | 23.8% | 25.0% |
| Validation | 16.3% | 24.7% |
| Test | 23.4% | 28.6% |

![Query and code token length distributions](results/figures/sequence_lengths.png)

Nearly 29% of test functions exceed the code limit. This motivates code chunking in E14.

## 3. Model architecture

The model is a **shared Transformer bi-encoder**: the same encoder processes queries and code independently. This allows code embeddings to be computed before search.

```mermaid
flowchart TD
    Q[Search query] --> T[Shared BPE tokenizer]
    C[Source code] --> T
    T --> E[Shared Transformer encoder]
    E --> P[Masked mean pooling and L2 normalization]
    P --> QV[Query embedding]
    P --> CV[Code embedding]
    QV --> S[Cosine similarity]
    CV --> S
    S --> R[Ranked functions]
```

| Component | Configuration |
| --- | --- |
| Token and learned position embeddings | 256 dimensions |
| Encoder | 4 layers, 8 attention heads |
| Feedforward network | 1,024 dimensions, GELU |
| Pooling | Mean of non-special, non-padding tokens |
| Output | Normalized 256-dimensional vector |
| Trainable parameters | 5,273,088 |

Self-attention produces contextual token representations. Pooling converts the variable-length sequence into a fixed-size vector. Cosine similarity ranks functions; the score is not a probability.

### Contrastive learning

A batch of 32 query–code pairs produces a 32 × 32 similarity matrix. The diagonal contains positive pairs; other functions are in-batch negatives. Cross-entropy encourages each query to rank its paired function first.

### Baseline and metrics

TF-IDF uses tokenized identifiers (camelCase splitting, underscores and lowercase normalization) and cosine similarity.

- **Recall@K:** fraction of queries whose labelled function appears in the first K results.
- **MRR:** mean reciprocal rank, $\frac{1}{N}\sum_i 1/r_i$, where $r_i$ is the labelled function's rank.

Higher is better for both metrics.

## 4. Training experiments (E01–E08)

E01–E05 use 30k pairs, 5 epochs and seed 42. We select configurations using validation MRR. The two scheduler candidates are then confirmed for 10 epochs using seeds 42, 43 and 44. Later repeated experiments report means over these seeds.

### E01 — Optimizer and learning rate

| Optimizer | Learning rate | Validation MRR |
| --- | ---: | ---: |
| adamw | 1e-05 | 0.1802 |
| adamw | 0.0001 | 0.3397 |
| adamw | 0.001 | 0.0089 |
| adam | 1e-05 | 0.1845 |
| adam | 0.0001 | 0.2610 |
| adam | 0.001 | 0.4102 |
| sgd | 0.01 | 0.1714 |
| sgd | 0.05 | 0.0079 |
| sgd | 0.1 | Failed |

![Optimizer and learning rate comparison](results/figures/optimizer_comparison.png)

Adam with LR 0.001 performs best. SGD at 0.1 failed with non-finite loss.

### E02 — Batch size and temperature

| Batch size | τ = 0.025 | τ = 0.05 | τ = 0.1 |
| --- | ---: | ---: | ---: |
| 32 | 0.4021 | 0.4102 | 0.3950 |
| 64 | 0.2518 | 0.2589 | 0.2151 |
| 128 | 0.2574 | 0.2505 | 0.2282 |

![Validation MRR by batch size and temperature](results/figures/batch_temperature_heatmap.png)

Batch size 32 and temperature 0.05 give the highest MRR.

### E03 — Model capacity

| Model | Dimension / layers / heads | Validation MRR |
| --- | --- | ---: |
| Small | 128 / 2 / 4 | 0.3938 |
| Medium | 256 / 4 / 8 | 0.4102 |
| Large | 512 / 6 / 8 | 0.3547 |

![Model capacity comparison](results/figures/model_capacity.png)

The medium model wins under the five-epoch budget.

### E04 — Regularization

| Dropout | Validation MRR |
| ---: | ---: |
| 0.0 | 0.4095 |
| 0.1 | 0.4102 |
| 0.2 | 0.3993 |

![Dropout comparison](results/figures/regularization.png)

Dropout 0.1 is selected; weight decay stays at 0.01.

### E05 — Learning rate schedule

| Scheduler | 5 epochs (1 seed) | 10 epochs (3 seeds) |
| --- | ---: | ---: |
| Constant | 0.4102 | 0.4075 |
| Warmup + cosine | 0.2557 | 0.4601 |

![Learning curves for the scheduler comparison](results/figures/scheduler_curves.png)

Constant LR wins initially, but warmup + cosine wins after confirmation. We use the latter for final training.

### E06 — Data scaling

| Training pairs | Validation MRR ± SD | Mean training time (min) |
| --- | ---: | ---: |
| 10000 | 0.2296 ± 0.0084 | 1.45 |
| 30000 | 0.4601 ± 0.0140 | 4.57 |
| 100000 | 0.5805 ± 0.0103 | 15.00 |

![Validation MRR versus training set size](results/figures/data_scaling.png)

More data improves retrieval substantially. Since epochs are fixed, larger datasets also receive more optimizer steps.

### E07 — Query augmentation (QA)

Qwen generates alternative descriptions for selected training pairs. During training, one original or paraphrased query is sampled per pair per epoch. The code, number of pairs and optimizer steps remain unchanged.

| Pairs with paraphrases | Validation MRR |
| --- | ---: |
| 0 | 0.4689 |
| 1000 | 0.4651 |
| 5000 | 0.4719 |
| 10000 | 0.4685 |

![Query augmentation coverage](results/figures/augmentation_scaling.png)

5,000 augmented pairs perform best at 30k (one seed). This coverage is used in E08.

### E08 — Ablation study

Hard-negative sampling (HNS) groups lexically similar examples in the same training batch. We test it separately from QA.

| 30k model | Validation MRR ± SD | Test MRR |
| --- | ---: | ---: |
| Vanilla | 0.4601 ± 0.0140 | 0.4311 |
| HNS | 0.4561 ± 0.0085 | 0.4255 |
| QA | 0.4678 ± 0.0075 | 0.4425 |
| QA + HNS | 0.4580 ± 0.0066 | 0.4292 |

![Ablation study: QA and hard negatives](results/figures/ablation.png)

QA gives a small improvement. HNS does not help in this implementation. Vanilla and QA are trained on 100k pairs, three seeds each.

### Final training configuration and learning curves

| Setting | Value |
| --- | --- |
| Optimizer / LR | Adam / 0.001 |
| Batch size / temperature | 32 / 0.05 |
| Epochs | 10  |
| Scheduler | 5% warmup + cosine decay |
| Dropout / weight decay | 0.1 / 0.01 |
| Seeds | 42, 43, 44 |
| Hardware | NVIDIA RTX 5080, PyTorch |

![Training and validation contrastive loss](results/figures/loss_curves.png)

![Validation retrieval metrics over epochs](results/figures/validation_metrics.png)

Checkpoint selection uses the first epoch with maximum validation MRR. The selected demo encoder (QA, seed 43) reaches validation MRR 0.5929 at epoch 10. Its training loss decreases from 2.5720 to 0.0765; validation MRR continues to rise, although the training/validation loss gap grows.

In total, 48 unique runs were recorded (47 completed, 1 failed). Recorded training time: 3.73 hours; a final 100k run takes about 15 minutes. The demo run uses about 0.93 GiB peak CUDA allocation and a 21.1 MB checkpoint. Fixed seeds improve reproducibility but CUDA attention can remain nondeterministic.

Full measurements: [all runs](results/experiments.csv) · [epoch histories](results/learning_history.csv) · [validation summary](results/validation_summary.csv).

## 5. Original test evaluation (E09)

The initial comparison uses 1,000 held-out queries and 1,000 candidate functions. Neural rows are means across three seeds.

![Initial held-out comparison](results/figures/test_comparison.png)

The single Transformer learns semantic retrieval, but does not outperform TF-IDF on the standard benchmark. QA improves the 100k mean MRR from 0.5464 to 0.5572. We therefore improve inference, keeping all learned weights frozen. [Full E09 metrics and seed variation](results/test_summary.csv).

## 6. Improving inference (E13–E15)

The final system uses six existing 100k encoders (three vanilla and three QA). **TF-IDF is not part of the neural ranking.** No additional training is performed.

### E13 — Neural ensemble

Average cosine similarities across the six encoders. Validation compares three model groups (vanilla, QA, all six) and three aggregation methods (mean cosine, mean z-score, RRF).

![Ensemble validation configurations](results/figures/ensemble_validation.png)

All six + mean cosine wins: validation MRR **0.6166** (TF-IDF: 0.5954).

### E14 — Code chunking

Split long functions into overlapping windows of 254 content tokens (plus two special tokens), stride 127. The chosen score combines the original prefix and the most relevant window in each encoder:

$$
S(q,c)=\frac{1}{6}\sum_{m=1}^{6}\left[0.5s_{m,\mathrm{prefix}}+0.5\max_j s_{m,j}\right]
$$

![Chunk aggregation validation results](results/figures/chunking_validation.png)

The 50/50 prefix–maximum combination wins: validation MRR **0.6198**. Pure chunk pooling is worse than prefix-only retrieval.

### E15 — Query expansion

Qwen3:8b generates up to two alternative queries from the original text alone. It does not see the target code or relevance labels. The chosen method gives 75% weight to the original query and 25% to the mean of its alternatives:

$$
F(q,c)=0.75S(q,c)+0.25\operatorname{mean}_{a}S(a,c)
$$

If no valid alternatives are generated, the original score is retained.

![Query expansion validation configurations](results/figures/query_expansion_validation.png)

Mean 25 wins: validation MRR **0.6292**. The final pipeline is:

```mermaid
flowchart TD
    Q[User query] --> L[Qwen: up to two alternatives]
    Q --> E[Six frozen encoders]
    L --> E
    C[Candidate functions] --> W[Overlapping token windows]
    W --> E
    E --> S[Mean cosine and prefix/max chunk scores]
    S --> F[75% original + 25% alternatives]
    F --> R[Ranked functions]
```

### Original test progression (exploratory)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 48.2% | 72.0% | 79.0% | 0.5881 |
| Vanilla Transformer (100k) | 42.6% | 69.7% | 77.3% | 0.5464 |
| Transformer + QA (100k) | 43.7% | 70.3% | 77.6% | 0.5572 |
| E13 Ensemble | 48.3% | 75.3% | 81.4% | 0.6009 |
| E14 + Chunking | 48.7% | 75.6% | 80.9% | 0.6037 |
| **E15 + Expansion** | **49.4%** | **76.8%** | **82.0%** | **0.6127** |

![Test MRR progression after inference improvements](results/figures/final_test_progression.png)

Ensembling gives the largest inference-stage gain. E15 improves MRR by 4.2% over TF-IDF and 12.1% over vanilla. The original test had already been inspected before E13–E15, so these results are exploratory.

Full configuration metrics: [E13](results/evaluation/ensemble/metrics.csv) · [E14](results/evaluation/chunking/metrics.csv) · [E15](results/evaluation/query_expansion/metrics.csv).

## 7. Semantic robustness (E10, E16)

We retain 83 of 100 sampled test functions after removing noisy or mismatched descriptions. Each function has four query styles: original, paraphrased, conversational and low lexical overlap (332 queries total). Alternatives are LLM-generated and LLM-checked, not independently human-reviewed. All models search the same 1,000-function pool.

| Model | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 28.6% | 47.6% | 55.1% | 0.3734 |
| Vanilla Transformer (E10, 100k) | 29.3% | 51.6% | 60.0% | 0.3999 |
| Transformer + QA (E10, 100k) | 30.7% | 54.3% | 62.3% | 0.4196 |
| E13 Ensemble | 34.6% | 58.4% | 69.6% | 0.4579 |
| E14 Ensemble + Chunking | 35.5% | 59.3% | 70.5% | 0.4649 |
| E15 Final Neural System | 34.6% | 60.5% | 72.0% | 0.4711 |

![MRR by query style and retrieval system](results/figures/final_semantic_robustness.png)

| Query style | TF-IDF MRR | Final MRR | Relative gain |
| --- | ---: | ---: | ---: |
| Original | 0.5494 | 0.6087 | +10.8% |
| Paraphrased | 0.5948 | 0.6744 | +13.4% |
| Conversational | 0.3217 | 0.4460 | +38.6% |
| Low lexical overlap | 0.0279 | 0.1552 | 5.56× |

The final system improves overall MRR by **26.2%**. On low-overlap queries, TF-IDF finds the target in the top five only 1/83 times; the final system succeeds 19/83 times. MRR is 5.56× higher, but absolute MRR (0.1552) remains low.

Full results: [E10 single encoders](results/evaluation/robustness/metrics.csv) · [E16 final system](results/evaluation/final_robustness/metrics.csv).


## 9. Error analysis

Examples from E17 illustrate both strengths and failures. Explanations are hypotheses based on the code, not proven causes.

| Query / target | TF-IDF rank | Final rank | Interpretation |
| --- | ---: | ---: | --- |
| `return imagedata from colormap` / `toImageData` | 401 | 1 | Neural retrieval distinguishes the conversion direction. |
| `converts native arguments object to an array and applies function` / `applyArgs` | 145 | 1 | Neural model captures the intended behavior. |
| `allowReservedWords ...` / `parseEntityName` | 1 | 25 | Exact identifier matching favors TF-IDF. |

Source: [saved predictions](results/evaluation/independent/predictions.json) and [candidate snapshot](results/evaluation/independent/snapshot.json).

## 10. Efficiency and demonstration

| E09 measurement | TF-IDF (CPU) | QA encoder (GPU) |
| --- | ---: | ---: |
| Mean query latency | 0.373 ms | 1.995 ms |
| P95 latency | 0.493 ms | 2.381 ms |
| Throughput | 2,679 q/s | 501 q/s |
| Indexing (1,000 functions) | 0.048 s | 0.269 s |

![Single-encoder and baseline latency](results/figures/test_latency.png)

The final ensemble contains 31.64M encoder parameters, excluding Qwen. In E17, generation for 984 uncached queries took 263.3 s; neural batched processing took about 4.38 s across all six encoders. These are batch timings, not online latency. Final end-to-end latency is unmeasured.

The VS Code extension extracts JavaScript/TypeScript functions using Tree-sitter and returns code, file location and similarity score. It supports `single`, `chunking` and `final` retrieval modes. The final mode uses local Ollama.

```bash
python -m scripts.search_for_vscode --repository tests/fixtures/sample_repository --query "find a user by id" --mode final --device cuda
```

In the actual backend smoke test, `findUserById` ranks first (0.7380) among eight functions, with two Qwen alternatives and no warnings. UI and unseen-repository E11 evaluation are not confirmed by this test.

## 11. Reproducibility and limitations

See [README](README.md), [architecture](docs/ARCHITECTURE.md), [dataset card](docs/DATASET_CARD.md) and [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) for setup and checkpoint loading. Preserve [dataset manifest](data/manifest.json), [frozen selection](results/frozen_selection.json), the six checkpoints, tokenizer, Qwen caches and [dependency versions](requirements.txt).

- Only JavaScript is benchmarked; one known positive may not capture all valid answers.
- Exact duplicate checks do not exclude semantic clones. E17 reuses some old test repositories.
- Robustness queries are a constructed stress test, not independently human-validated user queries.
- The final system adds six-model inference cost and a pretrained Qwen dependency; its gains cannot be attributed solely to a single Transformer.
- E11 repository evaluation and final online latency have not been measured. Statistical claims should account for possible dependence between queries from the same repository.
- Respect individual source-code licenses and keep private workspace code and credentials local. Users must inspect retrieved code before reuse.

## 12. Conclusion

Training data scaling and QA improve the custom encoder, but its standard-test MRR remains below TF-IDF. Inference-only ensembling, chunking and expansion close the gap and improve retrieval. The final system achieves MRR **0.6320 vs 0.5963** on a new test subset and **0.4711 vs 0.3734** on the robustness benchmark. Its strongest relative advantage is on queries with low lexical overlap.


