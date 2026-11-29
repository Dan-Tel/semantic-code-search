# Semantic Code Search — Technical Documentation

This document explains how the system works, where each component is implemented, and how to run it. Experimental results and their interpretation are in [PROJECT_REPORT.md](PROJECT_REPORT.md).

## 1. What the system does

The system takes a natural-language query and returns the most relevant functions from a JavaScript or TypeScript repository.

For example, the query `find a user by id` should retrieve:

```typescript
function findUserById(users: User[], userId: number) {
    return users.find(user => user.id === userId);
}
```

Unlike keyword search, the neural system represents both text and code as numerical vectors (embeddings). Functions are ranked by similarity to the query embedding.

There are two separate stages:

- **Training:** learn how to represent queries and code in the same vector space using CodeSearchNet.
- **Inference:** use the saved models to search a repository. No model weights are changed.

## 2. System overview

```mermaid
flowchart TD
    A[CodeSearchNet] --> B[Clean and split data]
    B --> C[Train BPE tokenizer]
    B --> D[Training pairs]
    C --> E[Tokenize queries and code]
    D --> E
    E --> F[Shared Transformer]
    F --> G[Contrastive loss]
    G --> H[Update weights]
    H --> F
    F --> I[Select checkpoints using validation MRR]
    I --> J[Frozen neural models]
    K[Repository] --> L[Tree-sitter function extraction]
    L --> M[Code chunks]
    N[User query] --> O[Qwen query expansion]
    M --> J
    O --> J
    J --> P[Combine similarity scores]
    P --> Q[Ranked functions in VS Code]
```

The six final Transformer encoders were trained from scratch. Qwen is a separate pretrained model used to generate alternative query formulations. TF-IDF is an independent baseline, not part of final retrieval.

## 3. Data and preprocessing

**Implementation:** [data.py](semantic_code_search/data.py), [experiments.yaml](configs/experiments.yaml), [dataset card](docs/DATASET_CARD.md).

Each CodeSearchNet example provides a documentation string and its associated JavaScript function. This association is the positive training label; no manual classification labels are required.

| Split | Pairs | Purpose |
| --- | ---: | --- |
| Train | 100,000 | Learn model parameters |
| Validation | 1,000 | Select hyperparameters and checkpoints |
| Test | 1,000 | Evaluate retrieval |

The preparation script removes URLs and selected documentation tags, normalizes documentation whitespace, trims code, rejects empty code and queries shorter than four words, and filters duplicate normalized queries and code fingerprints. It preserves official splits and excludes repositories seen in earlier splits. This catches many overlaps, but not all semantic clones.

The dataset revision, split hashes, sample statistics and tokenizer hash are recorded in [data/manifest.json](data/manifest.json). The 10k, 30k and 100k training subsets are nested.

### Tokenization

**Implementation:** [tokenization.py](semantic_code_search/tokenization.py).

Byte-level BPE (Byte Pair Encoding) learns frequent combinations of bytes and merges them into tokens. It can represent unfamiliar identifiers using smaller pieces rather than requiring every word or function name in the vocabulary.

The shared tokenizer is trained on the queries and code of the first 5,000 training pairs. Its vocabulary contains 8,000 tokens. The same tokenizer is used for training and inference.

| Token | Meaning |
| --- | --- |
| `[CLS]` | Start of sequence |
| `[SEP]` | End of sequence |
| `[PAD]` | Padding for shorter sequences |
| `[UNK]` | Unknown token |

Illustrative tokenization (not actual vocabulary IDs):

```text
find user by id
        ↓
[CLS] find user by id [SEP] [PAD] [PAD]
        ↓
input_ids:      numerical token IDs
attention_mask: 1 1 1 1 1 1 0 0
```

The attention mask prevents the Transformer from attending to padding. Batches are padded to the longest sequence in that batch. Queries are limited to 64 tokens and code to 256, including special tokens. No stemming or stop-word removal is applied to neural inputs.

## 4. Transformer encoder

**Implementation:** [model.py](semantic_code_search/model.py), class `SmallCodeEncoder`.

We use a **shared bi-encoder**: a single Transformer processes queries and code separately, using the same weights. Unlike a cross-encoder, it does not need to process every query–function pair jointly.

```mermaid
flowchart LR
    A[Token IDs] --> B[Token embeddings]
    C[Position IDs] --> D[Position embeddings]
    B --> E[Add and normalize]
    D --> E
    E --> F[4 Transformer layers]
    F --> G[Masked mean pooling]
    G --> H[L2 normalization]
    H --> I[256-dimensional embedding]
```

| Component | Final encoder |
| --- | --- |
| Embedding dimension | 256 |
| Transformer layers | 4 |
| Attention heads | 8 (32 dimensions per head) |
| Feedforward hidden size | 1,024 |
| Activation | GELU |
| Dropout | 0.1 |
| Trainable parameters | 5,273,088 |

**Token embeddings** convert each token ID into a learned vector. **Position embeddings** tell the model where a token occurs. **Self-attention** allows tokens to exchange contextual information. Multiple attention heads can learn different relationships. Feedforward layers transform the resulting representations; residual connections and layer normalization support training.

After the Transformer, masked mean pooling averages only content-token vectors (excluding PAD, CLS and SEP). L2 normalization makes the resulting embedding have unit length. This makes the dot product equal to cosine similarity:

$$s(q,c)=\frac{q\cdot c}{\|q\|_2\|c\|_2}$$

A higher score means a closer match in the learned embedding space. It is **not** a calibrated probability of relevance.

## 5. How the model learns

**Implementation:** [training.py](semantic_code_search/training.py), [experiments.py](semantic_code_search/experiments.py).

Each batch contains 32 query–code pairs. The matching code is a positive example; the other codes in the batch act as negatives. The model should give the matching code a higher similarity than the alternatives.

For a small batch of three pairs, the desired similarity matrix looks like this:

| | Code 1 | Code 2 | Code 3 |
| --- | ---: | ---: | ---: |
| Query 1 | **High** | Low | Low |
| Query 2 | Low | **High** | Low |
| Query 3 | Low | Low | **High** |

The actual training code computes a query-to-code contrastive cross-entropy loss:

```python
logits = qv @ cv.T / cfg['temperature']
labels = torch.arange(logits.shape[0], device=device)
loss = F.cross_entropy(logits, labels)
```

With batch size 32, the score matrix is 32 × 32. Target `i` is the code at index `i`. Temperature (0.05) controls how sharply the softmax distinguishes high and low scores. Cross-entropy penalizes low probability assigned to the matching code. Backpropagation updates the shared encoder through both query and code branches.

| Training setting | Selected value |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Scheduler | 5% linear warmup, then cosine decay |
| Batch size | 32 |
| Weight decay | 0.01 |
| Final training | 10 epochs, 100k pairs per run |
| Seeds | 42, 43, 44 |

Warmup gradually increases the learning rate at the start; cosine decay reduces it later. Dropout and weight decay provide regularization. The study uses a fixed epoch budget; the checkpoint with the highest validation MRR is saved as `best.pt` (first occurrence in a tie). `last.pt` supports resuming interrupted training.

### Query augmentation (QA)

**Implementation:** [augmentation.py](semantic_code_search/augmentation.py), [generate_paraphrases.py](scripts/generate_paraphrases.py).

Qwen-generated paraphrases provide alternative descriptions of the same function. During training, selected pairs use either the original query or one of its paraphrases, chosen deterministically by seed, epoch and example index. The positive code and dataset size stay unchanged. The final QA runs use 5,000 pairs with alternatives. Semantic correctness of generated paraphrases is not guaranteed.

### Hard-negative sampling (HNS)

**Implementation:** [sampling.py](semantic_code_search/sampling.py).

Rather than placing only randomly selected pairs in a batch, HNS uses TF-IDF similarity between training queries to place similar examples together. Their codes become more challenging in-batch negatives. Every example still appears once per epoch. Similar functions can be genuinely relevant to the same query, creating false negatives. HNS did not improve the final ablation results and is not used in the six selected encoders.

## 6. How final search works

**Implementation:** [final_search.py](scripts/final_search.py), [ensemble.py](semantic_code_search/ensemble.py), [chunking.py](semantic_code_search/chunking.py), [query_expansion.py](semantic_code_search/query_expansion.py).

The application uses Tree-sitter to extract named functions and methods from `.js`, `.jsx`, `.ts` and `.tsx` files, including named arrow functions. It retains the source path, name, kind, lines and code. Dependency and build directories are skipped. This is syntactic parsing, not full program execution or semantic analysis.

```mermaid
flowchart TD
    A[Repository functions] --> B[Overlapping code windows]
    C[User query] --> D[Original and up to 2 Qwen alternatives]
    B --> E[6 frozen Transformer encoders]
    D --> E
    E --> F[Cosine scores for query and chunk]
    F --> G[50% prefix + 50% max chunk per model]
    G --> H[Average across 6 models]
    H --> I[75% original + 25% mean alternatives]
    I --> J[Sort and return top-k functions]
```

### Ensemble — E13

Three vanilla and three QA-trained encoders, all trained on 100k pairs, independently calculate similarity scores. We average scores rather than mixing embeddings from different learned spaces. The six encoders contain about 31.64 million parameters in total, excluding Qwen.

### Code chunking — E14

Long functions are split into windows of 254 content tokens plus CLS and SEP. The stride is 127 content tokens; the last window is anchored at the end. This preserves the complete code instead of ignoring everything after token 256.

For each encoder and query, the function score is:

$$s_m(q,c)=0.5\,s_{prefix}+0.5\max_j s_{chunk_j}$$

The prefix preserves the original representation; the best matching chunk can recover useful information elsewhere in the function. Short functions have only one window, so their score is unchanged by chunk aggregation.

### Query expansion — E15

Local Qwen generates up to two alternative formulations of the user query. It receives only the query, not the correct function or candidate code. The original query and alternatives are scored separately. Let $S(q,c)$ be the average chunk-aggregated score across the six models. The final score is:

$$S_{final}(q,c)=0.75\,S(q,c)+0.25\,\mathrm{mean}_{i} S(q_i,c)$$

If there are no valid alternatives, only the original score is used. Queries longer than 1,500 characters skip expansion in the application. The weights were selected using validation MRR. All three inference improvements leave trained weights unchanged.

## 7. Evaluation and baseline

**Implementation:** [evaluation.py](semantic_code_search/evaluation.py), [benchmark.py](semantic_code_search/benchmark.py), [tfidf.py](semantic_code_search/baselines/tfidf.py).

TF-IDF assigns larger weights to terms that are informative in the candidate code collection. The baseline splits camelCase, replaces underscores, lowercases the text and fits the vectorizer on candidate code only. It transforms queries with the same vectorizer and ranks by cosine similarity. It does not learn from relevance labels.

Both methods rank the same candidate functions. Ties are resolved by fixed candidate order. A CodeSearchNet query has one labelled relevant function; the metrics do not guarantee that all other functions are truly irrelevant.

| Metric | Meaning (one relevant function) |
| --- | --- |
| Recall@1 | Fraction of queries with the target at rank 1 |
| Recall@5 | Fraction with the target among the first 5 results |
| Recall@10 | Fraction with the target among the first 10 results |
| MRR | Mean reciprocal rank of the first relevant result |

For three queries with target ranks 1, 2 and 10, MRR is `(1 + 1/2 + 1/10) / 3 = 0.5333`; Recall@5 is 2/3.

E09 measures the frozen individual encoders. E13–E15 were selected on validation; their original-test measurements are exploratory because the test was already inspected. E16 uses 332 LLM-generated robustness queries (83 functions, four query styles); independent human review is missing. E17 evaluates the fixed final system on an additional disjoint official test subset, although some repositories from the old test recur. See the [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) and [report](PROJECT_REPORT.md) for results and limitations.

## 8. Repository map

| File or directory | Responsibility |
| --- | --- |
| `configs/experiments.yaml` | Dataset and experiment settings |
| `semantic_code_search/data.py` | Prepare and verify snapshots |
| `semantic_code_search/tokenization.py` | Train and load BPE |
| `semantic_code_search/model.py` | Transformer encoder |
| `semantic_code_search/training.py` | Loss, backpropagation and updates |
| `semantic_code_search/experiments.py` | Run experiments and save checkpoints |
| `semantic_code_search/augmentation.py`, `sampling.py` | QA and HNS |
| `semantic_code_search/evaluation.py`, `benchmark.py` | Ranking and evaluation |
| `semantic_code_search/parsing/` | Repository scanning and Tree-sitter |
| `semantic_code_search/search.py` | Single-encoder search |
| `semantic_code_search/ensemble.py`, `chunking.py`, `query_expansion.py` | E13–E15 |
| `semantic_code_search/final_robustness.py`, `independent.py` | E16–E17 |
| `semantic_code_search/reporting.py` | Generate result tables and plots |
| `scripts/final_search.py` | Final application retriever |
| `scripts/search_for_vscode.py` | Backend CLI returning JSON |
| `scripts/vscode_answer.py` | Optional local LLM answer generation |
| `vscode-extension/` | VS Code commands and interface |
| `tests/` | Automated tests and small example repository |
| `results/` | Experiment records, predictions and figures |

## 9. Run the application

Run commands from the repository root. Python 3.11 or 3.12 is recommended by the project. Install the appropriate PyTorch wheel for the GPU (see [README.md](README.md)), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

The main dependency versions are listed in [requirements.txt](requirements.txt): PyTorch 2.10.0, tokenizers 0.22.2, scikit-learn 1.8.0 and tree-sitter 0.25.2. The recorded training device was NVIDIA RTX 5080. CPU and MPS are also supported by the backend.

### Required artifacts (no retraining)

| Mode | Files and services required |
| --- | --- |
| `single` | `checkpoints/best.pt`, `checkpoints/tokenizer.json` |
| `chunking` | `artifacts/tokenizer.json`, E13–E15 selection JSONs, six `results/runs/<id>/best.pt` files |
| `final` | Same as chunking + local Ollama with the frozen Qwen model/digest |

The selection files are `results/evaluation/ensemble/selection.json`, `results/evaluation/chunking/selection.json` and `results/evaluation/query_expansion/selection.json`. They record the selected methods and run IDs. The backend checks checkpoint and tokenizer hashes before inference. Copy the saved files together; a new tokenizer is incompatible with old embeddings. No training snapshots are required for application inference.

Check Ollama with `ollama list`. The model name and digest must match the E15 selection. If Qwen is unavailable or differs, use `chunking` mode explicitly.

```bash
python -m scripts.search_for_vscode --repository tests/fixtures/sample_repository --query "find a user by id" --mode final --device cuda
```

The backend returns JSON containing `results` (function name, path, lines, code and similarity score), `search_query`, `function_count`, `device`, `retrieval_mode`, `alternatives`, `chunk_count` and warnings. The local smoke test returned `findUserById` at rank 1 with similarity 0.7380; it contained eight short functions, so it did not test long-function chunking.

### VS Code integration

1. Open `vscode-extension/` in VS Code and press F5.
2. Open a trusted JS/TS workspace in the Extension Development Host.
3. Set `semanticCodeSearch.backendPath` to the Python project root and `semanticCodeSearch.pythonPath` to the virtual environment executable if required.
4. Set `semanticCodeSearch.retrievalMode` (`final`, `chunking`, `single`) and run **Search Code with AI** from the Command Palette.

`semanticCodeSearch.topK` controls how many functions are returned (default 5). **Ask Code with AI** optionally generates a natural-language answer from retrieved code using local Ollama; install `requirements-rag.txt` for this feature. Answer quality is not measured by the retrieval benchmarks. The extension launches a Python subprocess; the repository is parsed and indexed on every invocation. There is no persistent embedding cache.

## 10. Reproducibility and limitations

The historical configuration, dataset manifest, tokenizer, paraphrases, checkpoints and selection JSONs should be preserved together. `results/experiments.csv`, `results/learning_history.csv` and `results/evaluation/` contain the measurements. Generate plots from existing results with:

```bash
python -m semantic_code_search report
```

For a **new study only**, the documented training sequence is `prepare`, `augment`, `tune`, `scaling`, `ablation`, `evaluate`, then `report` through `python -m semantic_code_search`. The later inference-only modules are run separately, e.g. `python -m semantic_code_search.ensemble --device cuda`. Do not restart training or regenerate the tokenizer for the frozen study. Preserve the historical training-code version and dependency environment; the final integration is a later code revision. See [README.md](README.md) for the full command sequence.

Current limitations:

- The model was trained on JavaScript; broader language and repository generalization is not established by the small demo.
- Query truncation, noisy documentation and incomplete relevance labels can cause errors. Chunking addresses code truncation, not query truncation.
- Six encoders and Qwen require more resources than a single encoder. End-to-end interactive latency has not been measured; batched benchmark timing is not that measurement.
- The repository evaluation E11 is unrun. The backend smoke test is not a substitute for a full VS Code integration test.
- Ollama runs locally. Query expansion sends only the query; optional answer generation also passes retrieved source snippets. Use trusted workspaces and respect source-code licenses; do not publish credentials or unauthorized code.
