# Promotion gates

`mlplatform/registry/promotion_gate.py` promotes the newest *Staging* version to *Production* only if no gate
fails. Every verdict is written to `gate_result.json` and attached to the model version as `gate.<name>` tags.
`python -m pytest tests/test_gate.py` and `scripts/gate_e2e.sh` (run in CI) show a good model promoted, a bad model
blocked with Production untouched, and a rollback.

| gate | measures | default | why this value |
|---|---|---|---|
| accuracy | logged `final_loss` (policy-specific) | BC 5e-4, diffusion 0.1 | BC: untrained first-epoch loss ~1.1e-3, converged ~1.7e-4; the original 1e-2 let an untrained network through. Diffusion loss is noise-prediction MSE on a different scale (first epoch ~0.6, converged ~0.04). |
| success | closed-loop success rate over 50 simulator episodes, seeds disjoint from demo generation | >= 0.80 | Training loss does not prove the task gets done. In this repo the diffusion policy reaches 0.675 success (`results/diffusion_eval.json`) and would be blocked. |
| latency | p95 batch-1 CPU forward pass | <= 10 ms | Budget for the control loop; override with `--max-latency-ms`. |
| drift | Evidently share of drifted features, reference vs current observations | < 0.5 | Pass `--reference-data` and `--current-data` for real drift. With only `--data` the gate splits the file by episode parity and says so: that checks the wiring, it is not production drift. A missing dataset is reported as *skipped* (or a failure with `--require-drift-data`), never as a silent pass. |

Known limitations
- The accuracy gate uses *training* loss. A held-out validation loss would be stronger.
- MLflow model-registry **stages** are deprecated upstream (aliases replace them). The code pins `mlflow<3`; migrating
  to aliases is the next step before upgrading.
- The success gate runs a 2-D simulator, not a physical robot.
