# Semantic Code Search

Retrieve source-code functions from natural-language queries. We train a shared Transformer encoder from scratch on JavaScript CodeSearchNet documentation–function pairs using query-to-code in-batch contrastive learning. TF-IDF + cosine similarity is the **only external baseline**. Query augmentation (QA) and hard-negative sampling (HNS) are optional controlled training interventions. The VS Code extension demonstrates retrieval and optional local Ollama question answering; The original E01–E12 retrieval benchmark uses no inference-time LLM; E15–E17 explicitly use Qwen for query-only expansion.

## 1. Setup

Python 3.11 or 3.12 is recommended. Run commands from the repository root. Use the same Python environment for all stages.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# NVIDIA GPU (e.g. RTX 5080): install a CUDA 12.8 PyTorch wheel first:
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

On macOS/CPU omit the CUDA-wheel command. PyTorch selects CUDA, then MPS, then CPU automatically; use `--device cpu|cuda|mps` before the subcommand to override training/evaluation. Check `torch.cuda.is_available()` and GPU model before training. Direct dependencies are pinned; record the full environment with `python -m pip freeze > results/environment.txt`. The CUDA driver and GPU wheel must be compatible. `requirements-rag.txt` adds optional local Ollama support.

## 2. Recommended execution sequence

```bash
python -m semantic_code_search prepare
python -m semantic_code_search augment --target 10000
python -m semantic_code_search tune
python -m semantic_code_search scaling
python -m semantic_code_search ablation
python -m semantic_code_search evaluate
python -m semantic_code_search report
```

Equivalent Makefile targets: `make prepare`, `make augment`, `make tune`, `make scaling`, `make ablation`, `make evaluate`, `make report`, `make demo`, `make test`. `make reproduce` runs the automatic benchmark pipeline; it deliberately stops if the necessary paraphrases or data are unavailable. Once frozen, it only reevaluates the selected checkpoints and regenerates reports. Use Python commands on Windows without Make.

`prepare` resolves the configured dataset revision to a commit and saves official split snapshots and a freshly trained tokenizer. Exact sizes are enforced after cleaning and deduplication. If fewer than 100k eligible training examples remain, choose feasible nested sizes **before training**: change `dataset.train_size`, `protocol.scaling_sizes`, `protocol.final_size` together (and `base.train_size` if needed), and prepare a fresh snapshot. Do not silently fall back to another split or dataset.

The original archive includes 10k paraphrased entries indexed against the old 30k training stream. They are retained in `artifacts/legacy_paraphrases.json`. `augment` migrates only entries that match both original index and cleaned query in the new training data, assigns stable IDs, and rejects exact overlap with held-out queries. Deduplication or a different upstream snapshot may leave fewer than 10k valid entries. If this happens, either lower the augmentation grid **before starting a study** (including the command target), or generate missing entries locally:

```bash
ollama pull qwen3:8b
# Ollama server must be running at localhost:11434.
python -m semantic_code_search augment --target 10000 --generate-missing
```

Generation can resume from saved entries. Legacy entries have no source-code hash; matching index + query is a best-effort migration, not cryptographic verification of original code. Regenerate or manually review them if uncertain. Persist the final `artifacts/paraphrases.json` for reproducibility; LLM regeneration is not guaranteed bitwise deterministic. No external API keys are needed.

### Run just one experiment

```bash
python -m semantic_code_search experiment E01
python -m semantic_code_search experiment E02
python -m semantic_code_search experiment E03
python -m semantic_code_search experiment E04
python -m semantic_code_search experiment E05
python -m semantic_code_search confirm
python -m semantic_code_search experiment E06
python -m semantic_code_search experiment E07
python -m semantic_code_search experiment E08
python -m semantic_code_search experiment E09
```

Each later stage requires its earlier stage(s). Completed runs with identical configuration/data/code/environment fingerprints are reused. Incomplete training resumes from the last completed epoch (`last.pt`). One study must run sequentially (no concurrent writers). Changing the YAML after preparing/training requires a new study: archive `data/`, `artifacts/tokenizer.json`, `artifacts/paraphrases.json`, `results/study.json`, `results/frozen_selection.json`, `results/runs/`, and `results/evaluation/` as appropriate; never edit a frozen study to improve test results.

## 3. Experiment matrix

| ID | Experiment | Protocol |
|---|---|---|
| E01 | Optimizer and learning rate | AdamW/Adam × 1e-5, 1e-4, 1e-3; SGD momentum 0.9 × .01, .05, .1 |
| E02 | Batch size × temperature | 32/64/128 × .025/.05/.1 |
| E03 | Model capacity | Small (128/2/4), medium (256/4/8), large (512/6/8): embedding/layers/heads |
| E04 | Regularization | Dropout 0/.1/.2; weight decay .01 fixed |
| E05 | LR schedule | Constant vs 5% linear warmup + cosine decay |
| Confirm | Configuration confirmation | Top two E05 configurations, 10 epochs × seeds 42/43/44 |
| E06 | Data scaling | Nested 10k/30k/100k training pairs × 3 seeds, 10 epochs |
| E07 | Augmentation coverage | 0/1k/5k/10k pairs with paraphrases, fixed 30k, seed 42 |
| E08 | Ablation | 2×2 QA/HNS, 30k × 3 seeds; train selected variant and vanilla at 100k |
| E09 | Final held-out comparison | TF-IDF vs frozen 30k ablation and 100k final checkpoints |
| E10 | Semantic robustness | 83 retained functions × 4 query styles; same held-out candidate pool |
| E11 | Repository evaluation | 30–50 human-labelled queries, all extracted functions, unseen repository |
| E12 | Error analysis | Saved correct/incorrect cases; qualitative review |
| E13 | Neural ensemble | Six frozen 100k models; mean cosine selected on validation |
| E14 | Code chunking | 50% prefix + 50% max chunk, validation-selected |
| E15 | Query expansion | Qwen3:8b, 75% original + 25% mean alternatives |
| E16 | Final semantic robustness | Fixed E13–E15 on the E10 queries |
| E17 | Independent evaluation | New 1k official test pairs, fixed E15, seed 2027 |

E01–E05 use 30k, five epochs, seed 42. Each stage starts from the preceding winner. This is a sequential search, not exhaustive global optimization; the confirmation only revisits the two scheduler candidates from E05. The YAML is the source of truth. `patience=0` fixes epoch budget for fair scaling/ablation; `protocol.final_patience` may be set to a positive value before the study for validation-MRR early stopping. The checkpoint is always the first epoch attaining the highest validation MRR. We do not choose a model using test data. If QA/HNS do not beat vanilla on mean validation MRR, only vanilla is advanced at 100k. All 30k ablation variants remain in the final table (separate rows by training size).

## 4. Independent evaluation and manual labels

E09 uses a single frozen pool of test code and associated documentation queries. TF-IDF fits unsupervised IDF statistics on the candidate code index (not queries/labels); both methods search identical functions and use deterministic tie breaking by candidate order. Neural models use training-only learned weights. Recall@1/5/10 and full MRR are primary retrieval metrics. See [protocol](docs/EXPERIMENT_PROTOCOL.md).

E10/E11 templates are intended for verified labels. The actual E10/E16 study uses 83 retained functions and LLM-authored, AI-reviewed query variants; no independent human review was performed. The `reviewed` field denotes acceptance by the preparation workflow, not proof of human validation. E11 has not been measured. Generate templates only after freezing:

```bash
python -m semantic_code_search robustness-template
# Edit results/robustness_labels.json: fill 3 query variants for every function; reviewed=true only after verification.
python -m semantic_code_search robustness

python -m semantic_code_search repository-template /path/to/unseen-repository
# Edit results/repository_labels.json: 30–50 queries, relevant_ids from candidates, repository_not_in_training=true only after checking provenance.
python -m semantic_code_search repository-eval

python -m semantic_code_search report
```

For E12, inspect `results/evaluation/<suite>/error_analysis.json`, fill `error_category` and `analysis` fields (examples: lexical confusion, semantic confusion, truncation, ambiguity, possible false negative, domain mismatch). Original predictions are preserved separately. Do not use these observations to change the already reported model.

## 5. Results and graphics

```text
results/
  legacy/history.csv          # actual old experiments; incompatible evaluation protocol
  study.json                  # group membership + selected hyperparameters
  frozen_selection.json       # selected run IDs + hashes, before test
  runs/<config-hash>/         # config.json, history.csv, summary.json, best.pt, last.pt
  experiments.csv             # all completed runs
  learning_history.csv         # combined epoch-level measurements
  validation_summary.csv      # group averages and SD, n
  dataset_statistics.json     # counts, lengths and truncation rates
  test_metrics.csv            # per-seed test/robustness/repository measurements
  test_summary.csv            # aggregated by suite, model, size and query type
  evaluation/<suite>/         # metrics.csv, predictions.json, error_analysis.json
  figures/                    # PNG and SVG, rebuilt by report
checkpoints/
  best.pt                     # demo checkpoint chosen by validation MRR
  tokenizer.json              # exact paired tokenizer
```

`report` produces learning curves, tuning plots, batch/temperature heatmap, scaling/ablation, baseline comparison, latency, rank distribution, robustness and sequence-length plots when their underlying measurements exist. No placeholder data. Legacy plots are clearly labelled; new results remain absent until measured. Commit final tables/figures and reviewed labels to Git, not large datasets/checkpoints; publish the checkpoint + tokenizer together as a GitHub release or authorized storage, and document the link in the README. Preserve the resolved dataset revision/manifest and full environment with the final report.

## 6. Demo

After E08 exports the selected checkpoint:

```bash
python -m semantic_code_search demo --repository tests/fixtures/sample_repository --query "find a user by id"
python -m semantic_code_search demo --repository /path/to/your/project --query "parse request headers"
```

For VS Code, open `vscode-extension/`, press F5 to launch the Extension Development Host, open a target JS/TS workspace, and use **Search Code with AI**. Set `semanticCodeSearch.backendPath` to this project root and `semanticCodeSearch.pythonPath` to its environment executable when needed. The legacy single-mode backend reads `checkpoints/best.pt` and `checkpoints/tokenizer.json`. The extension now defaults to E15; see Section 8 for its six checkpoints and settings. No training data is required for demo inference. **Ask Code with AI** is optional: install `requirements-rag.txt`, run local Ollama with Qwen3:8b, and enable rewrite as desired. The extension requires a trusted workspace; the code is read locally. Parser handles named declarations, methods and named arrow/function expressions; unsupported anonymous/dynamic code is a limitation.

## 7. Technical documentation and verification

- [Experiment protocol and metrics](docs/EXPERIMENT_PROTOCOL.md)
- [Dataset card](docs/DATASET_CARD.md)
- [Architecture and training](docs/ARCHITECTURE.md)
- [Migration and verification notes](docs/MIGRATION.md)

The source-only archive does not include the trained weights or primary dataset snapshots. Full-scale experiments were run on the training machine; the updated VS Code integration must be smoke-tested locally. The included tests cover offline training orchestration and ranking; real BPE/parser integration is skipped if dependencies are unavailable. Do not present the synthetic test results as research measurements.

## 8. Final retrieval system and measured results

E13–E17 add inference-only methods; no weights were updated after E08. The final system averages six 100k encoders (three vanilla and three QA), scores overlapping code windows with 50% prefix + 50% maximum, then combines original and up to two query-only Qwen alternatives with weights 75% / 25%. TF-IDF remains a separate baseline, never a component of the neural retriever. All E13–E15 choices were made on validation MRR; the previously inspected test is exploratory. E17 uses an additional disjoint official test subset, fixed after E15 selection, not a new training run.

| Evaluation | TF-IDF MRR | Final neural MRR | Recall@1 (TF-IDF / final) | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Original test, E15 (exploratory) | 0.5881 | 0.6127 | 48.2% / 49.4% | 72.0% / 76.8% | 79.0% / 82.0% |
| E17 new test subset | 0.5963 | 0.6320 | 47.8% / 52.0% | 73.7% / 77.0% | 81.4% / 85.3% |
| E16 robustness (332 queries) | 0.3734 | 0.4711 | 28.61% / 34.64% | 47.59% / 60.54% | 55.12% / 71.99% |
| E16 low lexical overlap (83 queries) | 0.0279 | 0.1552 | 0% / 6.02% | 1.20% / 22.89% | 10.84% / 33.73% |

Sources: `results/evaluation/{query_expansion,independent,final_robustness}/metrics.csv`. E17 is the primary final-system evaluation. It excludes exact ID/code/query overlaps and train/validation repositories; 652 of 1,000 pairs come from repositories also seen in the earlier test. Semantic clones and incomplete relevance labels remain possible. Robustness results are a controlled LLM-generated stress test, not representative user traffic. E11 is unrun. E18 end-to-end latency is unmeasured; batch processing times are not online latency.

### Run the final demo (no training)

Keep the following files from the training machine:

- `artifacts/tokenizer.json`
- `results/evaluation/{ensemble,chunking,query_expansion}/selection.json`
- `results/runs/<id>/best.pt` for each of the six IDs in the E15 selection.
- The original `checkpoints/best.pt` and `checkpoints/tokenizer.json` for single mode.

VS Code **Search Code with AI** defaults to `semanticCodeSearch.retrievalMode=final`. Set it to `chunking` for E14 without Qwen, or `single` for the original lightweight demo. Final mode requires the matching frozen Qwen model digest, and errors explicitly if unavailable; there is no silent fallback. Ollama receives only the query for expansion. Optional Ask mode separately sends retrieved snippets to local Ollama for answer generation; no additional rewrite in final mode. Interactive generation uses one query per request instead of benchmark batches of eight; outputs can differ. The index is rebuilt each invocation; there is no measured online latency for the new architecture.

```bash
python -m scripts.search_for_vscode --repository tests/fixtures/sample_repository --query "find a user by id" --mode final --device cuda
python -m scripts.search_for_vscode --repository tests/fixtures/sample_repository --query "find a user by id" --mode chunking --device cuda
python -m semantic_code_search report
```

`report` preserves original experiment tables and reads the later schemas separately; `results/final_inference_metrics.csv` and new figures summarize E13–E17 without inventing latency. Reproduction commands (only if deliberately rerunning an experiment):

```bash
python -m semantic_code_search.ensemble --device cuda
python -m semantic_code_search.chunking --device cuda
python -m semantic_code_search.query_expansion --device cuda
python -m semantic_code_search.final_robustness --device cuda
python -m semantic_code_search.independent --device cuda
```

Do not rerun `prepare` or training against this frozen study. The integration/reporting edits are post-study code changes, not the historical training source fingerprint. Preserve the original training code revision and saved records.
