# Run inside the app container:  docker compose exec app make test | make train
# (or on any machine with requirements.txt installed and PYTHONPATH=src)
PY ?= python
export PYTHONPATH := src

.PHONY: test train export-evidence up down mock logs ps

test:            ## run the full test suite
	$(PY) -m pytest

train:           ## train on DATASET_PATH, gate, register/promote, log to MLflow
	$(PY) -m nvda.train

export-evidence: ## copy runtime evidence from the volume into the repo-mounted path
	$(PY) scripts/export_evidence.py

# host-side helpers
up:
	docker compose up --build -d
down:
	docker compose down
mock:
	docker compose --profile mock up --build -d
logs:
	docker compose logs -f app
ps:
	docker compose ps
