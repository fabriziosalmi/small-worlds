PYTHON ?= python3 -B

.PHONY: help build validate test check stats gaps entropy benchmark dns-serve dns-query site-serve

help:
	@echo "Small Worlds targets:"
	@echo "  make build      Regenerate anchors, views, training splits, DAG graph, and DNS zonefile"
	@echo "  make validate   Run schema, typography, DAG, DNS wire, and regression checks"
	@echo "  make test       Run unit and break-test suite"
	@echo "  make check      Run validate + test"
	@echo "  make stats      Print dataset statistics"
	@echo "  make gaps       Show ID registry and coverage gaps"
	@echo "  make entropy    Run information-theoretic entropy and redundancy audit"
	@echo "  make benchmark  Export deterministic DAG-grounded LLM evaluation benchmarks"
	@echo "  make dns-serve  Start local CoreDNS server on 127.0.0.1:1053 via Docker"
	@echo "  make dns-query  Query big-bang.qa.small-worlds.example against local CoreDNS"
	@echo "  make site-serve Serve the static web explorer locally on http://127.0.0.1:8080/site/"

build:
	$(PYTHON) scripts/gen_anchors.py
	$(PYTHON) scripts/format_training.py
	$(PYTHON) scripts/split_datasets.py
	$(PYTHON) scripts/export_graph.py
	$(PYTHON) scripts/export_dns.py --strict
	$(PYTHON) scripts/export_benchmark.py

validate:
	$(PYTHON) scripts/validate.py
	$(PYTHON) scripts/export_dns.py --strict
	$(PYTHON) scripts/evaluate_dataset.py

test:
	$(PYTHON) -m unittest discover -s tests -v

check: validate test

stats:
	$(PYTHON) scripts/stats.py

gaps:
	$(PYTHON) scripts/find_gaps.py

entropy:
	$(PYTHON) scripts/entropy_audit.py

benchmark:
	$(PYTHON) scripts/export_benchmark.py

dns-serve:
	docker compose -f dns/docker-compose.yml up

dns-query:
	dig +short TXT big-bang.qa.small-worlds.example @127.0.0.1 -p 1053
	dig +short TXT _q.big-bang.qa.small-worlds.example @127.0.0.1 -p 1053
	dig +short TXT _meta.big-bang.qa.small-worlds.example @127.0.0.1 -p 1053
	dig +short TXT _prereq.interazioni-fondamentali.qa.small-worlds.example @127.0.0.1 -p 1053
	dig +short TXT ast-001.qa.small-worlds.example @127.0.0.1 -p 1053

site-serve:
	$(PYTHON) -m http.server 8080 --bind 127.0.0.1
