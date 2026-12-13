# Contributing

Thanks for looking. Bug reports, docs fixes and small features are welcome.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt onnxscript
make test        # pytest (about 10 s)
make lint        # ruff
make gate-e2e    # promote / block / roll back against a throw-away MLflow registry
```

## Workflow
1. Open an issue first for anything bigger than a typo, with a minimal reproduction if it is a bug.
2. Branch from `main`, keep the change focused, add or update a test.
3. `make lint test` must pass; CI also runs the gate e2e and `helm lint`/`kubeconform`.
4. Describe *why* in the PR; link the issue.

## Conventions
- Benchmarks and docs only state numbers a script in this repo produced, with the hardware they ran on.
- Gate thresholds change together with the rationale in `docs/GATES.md`.
- Helm changes must render for every values overlay (`k8s/helm/manipulation-policy/values-*.yaml`).

By contributing you agree your work is released under the MIT licence.
