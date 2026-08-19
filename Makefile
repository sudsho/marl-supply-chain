PY ?= python
CONFIG ?= experiments/small_chain.yaml
SEED ?= 0

.PHONY: install test test-fast smoke train eval viz clean docker-build docker-run

install:
	pip install -r requirements.txt

smoke:
	$(PY) scripts/smoke.py

test:
	pytest -q

test-fast:
	pytest -q -k "not slow"

train:
	$(PY) -m src.train --config $(CONFIG) --seed $(SEED)

eval:
	$(PY) -m src.eval --config $(CONFIG) --episodes 30 \
	  --out runs/eval_results.json

viz:
	$(PY) -m src.visualize --config $(CONFIG) --run-dir runs/$(notdir $(basename $(CONFIG)))_seed$(SEED)

clean:
	rm -rf runs/ mlruns/ wandb/ __pycache__ .pytest_cache

docker-build:
	docker build -t marl-supply-chain:latest -f deploy/Dockerfile .

docker-run:
	docker run --rm -it -v $(PWD)/runs:/app/runs marl-supply-chain:latest \
	  python -m src.train --config $(CONFIG)
