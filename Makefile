PYTHON ?= python
CONFIG ?= configs/experiments.yaml
CLI = $(PYTHON) -m semantic_code_search --config $(CONFIG)
.PHONY: prepare augment tune scaling ablation evaluate report reproduce demo experiment test
prepare:
	$(CLI) prepare
augment:
	$(CLI) augment
# E01–E05 plus confirmation
tune:
	$(CLI) tune
scaling:
	$(CLI) scaling
ablation:
	$(CLI) ablation
evaluate:
	$(CLI) evaluate
report:
	$(CLI) report
reproduce:
	$(CLI) reproduce
demo:
	$(CLI) demo
experiment:
	$(CLI) experiment $(ID)
test:
	$(PYTHON) -m pytest -q
