UV ?= uv
PY = .venv/bin/python
PORT ?= 8000
SOURCE ?= mock

.PHONY: setup install dashboard-build init run dashboard services observe stop-services test check discover discover-models up hosted-benchmark demo collect train benchmark replay experiments local-benchmark
setup: install
	$(MAKE) dashboard-build init
install:
	$(UV) sync --locked
	cd dashboard && npm ci --no-audit --no-fund
dashboard-build:
	cd dashboard && npm run build
init:
	$(PY) -m inferopt.admin init
run:
	$(PY) -m uvicorn inferopt.app:app --host 127.0.0.1 --port $(PORT) --no-proxy-headers
dashboard:
	cd dashboard && npm run dev
up: services
services:
	docker compose up -d --wait redis
observe: init
	docker compose --profile observe up -d
stop-services:
	docker compose --profile observe stop
test:
	$(PY) -m pytest
	cd dashboard && npm test
check:
	.venv/bin/ruff check inferopt tests ops
	.venv/bin/mypy
discover-models: discover
discover:
	$(PY) -m inferopt.admin discover --mode openrouter
demo:
	$(PY) -m inferopt.admin demo --mode mock
collect:
	$(PY) -m inferopt.evaluation collect --source $(SOURCE)
train:
	$(PY) -m inferopt.evaluation train --source $(SOURCE)
benchmark:
	$(PY) -m inferopt.evaluation benchmark --source $(SOURCE)
replay:
	$(PY) -m inferopt.evaluation replay --source $(SOURCE) --output var/replay.json
experiments:
	$(UV) sync --locked --extra experiments
	$(PY) -m inferopt.evaluation benchmark --source $(SOURCE) --compare-estimators --output var/experiments.json
hosted-benchmark:
	$(PY) -m inferopt.hosted_benchmark
local-benchmark:
	$(PY) -m inferopt.local_benchmark --out benchmarks/local-ollama.json
