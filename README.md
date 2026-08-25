# BankNLP Reliability Lab

Reproducible BANKING77 research repository for comparing full fine-tuning, LoRA,
a small student, and the same student trained with logit distillation. The project
also evaluates confidence calibration, selective escalation, far-OOD detection,
deterministic text perturbations, hard confusions, and inference efficiency.

The repository extends the original `banknlp-lab` MVP without replacing its
TF-IDF baseline, transformer training path, FastAPI service, or monitoring code.

## Research questions

1. What quality–efficiency trade-off does LoRA make relative to full DistilBERT fine-tuning?
2. Does logit distillation improve a fixed tiny-student architecture over hard labels alone?
3. Can confidence and escalation thresholds be fitted without test leakage?
4. How do the models behave on far-OOD inputs and deterministic realistic perturbations?

## Leakage and reporting rules

- Official BANKING77 train is split 90/10 with stratification and seed 42.
- Early stopping and checkpoint selection use validation macro-F1 only.
- Temperature is fitted on validation NLL only.
- Selective thresholds are chosen on validation only.
- OOD validation selects an operating point; OOD test is final evaluation only.
- Official test evaluation requires both `evaluation.evaluate_test: true` and CLI
  `--allow-test`; every access is appended to `artifacts/test_access_log.jsonl`.
- Logits and predictions are joined by stable SHA-256 `example_id`, never row position alone.
- Synthetic smoke results are explicitly marked and excluded from research tables.
- Report numbers are generated from saved artifacts. Do not type experimental numbers into docs.

## Setup

Python 3.11+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Local validation

Run all tests:

```bash
pytest -q
```

Run an offline one-step smoke. It uses a tiny synthetic PyTorch model, touches no
official test data, downloads no model, and verifies the runner, optimizer,
checkpoint, logits, manifest, registry, and resume path:

```bash
python scripts/run_reliability_lab.py \
  --config configs/reliability/student.yaml \
  --smoke
```

The synthetic backend is a wiring test, not evidence about BANKING77 quality.

## Data

Prepare BANKING77 with the original preprocessing and label mapping:

```bash
python scripts/download_data.py --dataset banking77 --output data/processed
```

The research configs pin `PolyAI/banking77` to commit
`90d4e2ee5521c04fc1488f065b8b083658768c57`. The raw-CSV fallback is independently
pinned to upstream commit `57ec275d8078af65b7731c2a98be812d844a6d6b`;
prepared file hashes are recorded in each run manifest.

Prepare explicit CLINC OOS validation/test examples for far-OOD evaluation:

```bash
python scripts/prepare_ood.py \
  --output data/processed/clinc_oos \
  --revision <PINNED_REVISION>
```

Model revisions, the split protocol, selection rules, and the cloud stage order are
frozen in `configs/reliability/protocol.yaml`. Any intentional change creates a new
protocol version rather than silently changing this one.

## Fixed experiments

Tracked TF-IDF + logistic-regression baseline:

```bash
python scripts/run_reliability_lab.py \
  --config configs/reliability/baseline.yaml
```

Teacher/full fine-tuning:

```bash
python scripts/run_reliability_lab.py \
  --config configs/reliability/teacher.yaml
```

DistilBERT LoRA (`r=8`, `alpha=16`, `q_lin`/`v_lin`):

```bash
python scripts/run_reliability_lab.py \
  --config configs/reliability/lora_r8.yaml
```

Plain `prajjwal1/bert-tiny` student:

```bash
python scripts/run_reliability_lab.py \
  --config configs/reliability/student.yaml
```

For KD, replace `REPLACE_WITH_TEACHER_RUN` in
`configs/reliability/student_kd.yaml` with the completed teacher run ID. The
teacher cache is verified against hard labels by stable ID before training:

```bash
python scripts/run_reliability_lab.py \
  --config configs/reliability/student_kd.yaml
```

The plain and distilled student configs use the same architecture, seed, split,
optimizer settings, and stopping rule. Only the objective changes.

## Final test gate

Only after configurations, checkpoints, calibration procedure, and threshold
rules are frozen, set `evaluation.evaluate_test: true` in the relevant config and run:

```bash
python scripts/run_reliability_lab.py \
  --config <FROZEN_CONFIG> \
  --allow-test
```

The runner refuses test access during `--smoke` and records final access in the ledger.

## Offline reliability evaluation

Fit temperature and two required selective policies from each run's validation logits:

```bash
python scripts/evaluate_reliability.py \
  --registry artifacts/experiments.csv
```

Generated per-run files include:

```text
temperature.json
selective_policies.json
reliability_bins.csv
risk_coverage.csv
reliability_metrics.json
inference_bundle.json       # when exported for API use
```

The required policies are maximum validation coverage at:

- selective accuracy at least 0.97;
- critical unsafe rate at most 0.05.

When a constraint cannot be met, the nearest point and its violation are stored.

## OOD and robustness

Export aligned logits for any prepared parquet split:

```bash
python scripts/export_logits.py \
  --checkpoint artifacts/runs/<RUN_ID>/checkpoint \
  --input data/processed/clinc_oos/validation.parquet \
  --output artifacts/runs/<RUN_ID>/ood_val_logits.npz
```

The OOD evaluator compares maximum softmax probability, top-two margin,
negative predictive entropy, and energy with explicit score orientation. It
reports AUROC, AUPR-OOD, FPR@95TPR, and ID coverage at 95% OOD recall.

Build final-test perturbations only after the test gate is open:

```bash
python scripts/build_robustness_suite.py \
  --input data/processed/test.parquet \
  --output data/processed/robustness_test.parquet \
  --run-id <FROZEN_RUN_ID> \
  --allow-test
```

Manually inspect at least 50 generated transformations before reporting them.
Synthetic perturbations are not a production or complete OOD evaluation.

After exporting perturbation logits, compute clean degradation, confidence/ECE
changes, and error-capture by the frozen selective policy:

```bash
python scripts/evaluate_robustness.py \
  --clean-logits artifacts/runs/<RUN_ID>/test_logits.npz \
  --transformed-data data/processed/robustness_test.parquet \
  --transformed-logits artifacts/runs/<RUN_ID>/robustness_logits.npz \
  --inference-bundle artifacts/runs/<RUN_ID>/inference_bundle.json \
  --output artifacts/runs/<RUN_ID>/robustness_metrics.json
```

## Efficiency benchmark

Run while the target hardware is still available:

```bash
python scripts/benchmark_models.py \
  --checkpoint artifacts/runs/<RUN_ID>/checkpoint \
  --output artifacts/runs/<RUN_ID>/benchmark.json \
  --device cuda
```

The benchmark separates model-only from end-to-end tokenization latency for
batch sizes 1, 8, and 32, with warmup and p50/p95/p99 latency plus throughput.
Never mix MPS and T4 timings in one hardware column.

## Report

Build tables and figures only from the registry and saved artifacts:

```bash
python scripts/build_report.py \
  --registry artifacts/experiments.csv \
  --output report
```

Smoke runs are excluded automatically; failed/interrupted runs remain visible.

## Artifact layout

```text
artifacts/
  experiments.csv
  cost_ledger.csv
  cloud_preflight.json
  frozen_inputs/           # exact protocol/config/job/requirements snapshot
  test_access_log.jsonl
  runs/<RUN_ID>/
    config.yaml
    manifest.json
    protocol.yaml
    model_metadata.json
    training_log.csv
    train_logits.npz        # teacher
    val_logits.npz
    test_logits.npz         # only after explicit final-test gate
    metrics.json
    checkpoint/
    stderr.log              # failed run
```

Completed matching config hashes are skipped on resume. A partial checkpoint is
not a completed run. The manifest records the exact dataset/model revisions,
source-tree and protocol hashes, package/CUDA versions, input hashes, artifact
sizes, and artifact SHA-256 checksums.

## Inference API

The original endpoints remain:

- `GET /health`
- `POST /predict`
- `POST /predict-batch`
- `GET /metrics`

A transformer config may reference a validation-fitted `calibration_bundle`.
The predictor divides logits by the stored positive temperature, returns
calibrated confidence, preserves argmax intent, and adds
`decision: accepted|escalate`. A mismatched model run ID is rejected.

Start the service explicitly (module import never opens a heavy checkpoint):

```bash
python scripts/serve.py --config configs/inference_transformer.yaml
```

## DataSphere execution

Cloud execution is intentionally separate from local implementation. Supply a
DataSphere Project ID and obtain budget approval before either command is run.

`jobs/smoke.yaml` is a real CUDA/download/checkpoint smoke using a 154-example
train-only subset. It is distinct from local synthetic `--smoke`, never reads
official test, is excluded from research tables, pins a CUDA-12-compatible
PyTorch environment, and exports a downloadable artifact archive:

```bash
datasphere project job execute \
  -p <DATASPHERE_PROJECT_ID> \
  -c jobs/smoke.yaml
```

Only after the cloud smoke succeeds, the prepared sequential T4 job may be
approved separately. It uses `gt4.1`, an in-process 4h50m deadline, a
5-hour/1,000 RUB budget guard, a 4h20m optional-stage cutoff, and a 4h40m
save-only cutoff. It uses one GPU job rather than parallel instances:

```bash
python scripts/preflight_cloud_training.py
```

The preflight fails if a revision or training setting drifts, test evaluation is
enabled, the student/KD architecture differs, or the job target is not `gt4.1`.
The training job downloads only the official BANKING77 train split; official test
is not downloaded or opened during model training.

```bash
datasphere project job execute \
  -p <DATASPHERE_PROJECT_ID> \
  -c jobs/sweep_t4.yaml
```

The hourly rates in the guard are planning values from the handoff specification.
Re-verify current DataSphere pricing and the available instance type immediately
before approving the cloud run.

After any cloud run, verify in Billing that no GPU computation remains active.
The repository does not contain credentials, tokens, or service-account keys.

### Recovering a partial T4 job

If a sequential job fails after one or more completed stages, download its
artifact archive and copy or rename it to
`artifacts/reliability_t4_resume.tar.gz`. The recovery
job verifies the frozen protocol, model/data revisions, test-access flag, and
every saved artifact checksum before reusing completed runs. It then executes
only missing KD/repeated-seed stages and GPU benchmarks:

```bash
python scripts/preflight_t4_recovery_archive.py \
  --archive artifacts/reliability_t4_resume.tar.gz

datasphere project job execute --async \
  -p <DATASPHERE_PROJECT_ID> \
  -c jobs/resume_t4.yaml
```

The recovery job has its own one-hour deadline and a 170 RUB guard. Failed runs
remain in the registry; they are not overwritten or presented as results.

## Honest interpretation

- LoRA reduces trainable parameters but normally does not make the unchanged
  DistilBERT architecture much faster at inference.
- Distillation changes the training objective, not the student architecture;
  latency and size gains come from the student itself.
- Temperature scaling may improve NLL/ECE without changing accuracy.
- A negative KD result is valid after verifying ID alignment, KL direction,
  temperature-squared scaling, and CE/KD magnitudes.
- Single-seed results are pilots, not statistically robust conclusions.
- Do not call the system production-ready without real load and operational OOD tests.
