.PHONY: test lint gate-e2e loadtest bench train-bench helm
test:
	python -m pytest -q
lint:
	ruff check .
gate-e2e:
	bash scripts/gate_e2e.sh
helm:
	helm lint k8s/helm/manipulation-policy --set checkpoint.source=configMap --set checkpoint.configMapName=ck
bench:
	python benchmarks/hetero/hetero_benchmark.py --checkpoint checkpoints/bc_policy.pt
train-bench:
	python benchmarks/training/run_matrix.py --quick
