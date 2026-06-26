# BankNLP Lab

Production-like NLP pipeline for banking customer intent classification on [BANKING77](https://huggingface.co/datasets/PolyAI/banking77).

The project compares a classical TF-IDF + Logistic Regression baseline with a
DistilBERT classifier trained through a custom PyTorch loop. It also includes
banking business metrics for critical intents, FastAPI inference, request
monitoring, Docker, and tests.

## Problem Statement

Banks care about more than average accuracy. Missing an urgent request such as
`lost_or_stolen_card` or `compromised_card` can create direct customer risk, hence
this project tracks both ML quality and business-oriented risk metrics.

Input:

```json
{"text": "My card was stolen yesterday and I need to block it"}
```

Output:

```json
{
  "intent": "lost_or_stolen_card",
  "confidence": 0.97,
  "top_k": [{"label": "lost_or_stolen_card", "score": 0.97}],
  "is_critical": true,
  "is_uncertain": false,
  "latency_ms": 18.4
}
```

## Setup

Python 3.11+ is recommended. On MacBook Air M1 2020, the default transformer
config uses small batches and `device: auto`, which selects `mps` when available
and falls back to CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## Project Structure

```text
banknlp_lab/
  README.md
  pyproject.toml
  Dockerfile
  configs/
    baseline.yaml
    bert.yaml
    bert_smoke.yaml
    bert_5epoch.yaml
    bert_10epoch.yaml
    inference.yaml
    inference_transformer.yaml
  banknlp/
    data/          # BANKING77 loading, preprocessing, split utilities
    models/        # sklearn baseline and transformer dataset/model helpers
    training/      # baseline and custom PyTorch transformer training loops
    metrics/       # ML metrics, business metrics, calibration helpers
    inference/     # model registry and predictor interfaces
    monitoring/    # request logging, aggregate metrics, drift report
    api/           # FastAPI app and schemas
  scripts/
    download_data.py
    download_model.py
    train_baseline.py
    train_transformer.py
    evaluate_model.py
    serve.py
  tests/
    test_api.py
    test_metrics.py
    test_predictor.py
    test_preprocess.py
    test_splits.py
  data/            # ignored except .gitkeep
  artifacts/       # ignored except .gitkeep
  notebooks/       # placeholder for EDA/error analysis notebooks
```

## Data

Download and prepare BANKING77:

```bash
python scripts/download_data.py --dataset banking77 --output data/processed
```

Expected files:

```text
data/processed/train.parquet
data/processed/test.parquet
data/processed/labels.json
data/processed/dataset_report.json
```

Rows contain:

```text
text
label_id
label_name
split
```

## Training

Train the sklearn baseline:

```bash
python scripts/train_baseline.py --config configs/baseline.yaml
```

Artifacts:

```text
artifacts/baseline/model.joblib
artifacts/baseline/metrics.json
artifacts/baseline/error_analysis.csv
```

Model weights, trained artifacts, request logs, and processed data are not
included in the public repository. Yout can reproduce them with the data download and training commands
below.

Fine-tune DistilBERT with a custom PyTorch loop:

```bash
python scripts/train_transformer.py --config configs/bert.yaml
```

Run the longer 5-epoch DistilBERT experiment from the default Hugging Face
checkpoint:

```bash
python scripts/train_transformer.py --config configs/bert_5epoch.yaml
```

Run the overnight-style 10-epoch experiment with early stopping:

```bash
python scripts/train_transformer.py --config configs/bert_10epoch.yaml
```

If the first run gets stuck downloading model weights, pre-download them:

```bash
python scripts/download_model.py --model distilbert-base-uncased
```

Artifacts:

```text
artifacts/transformer/checkpoint/
artifacts/transformer/metrics.json
artifacts/transformer/training_log.csv
artifacts/transformer/error_analysis.csv
```

For quick local smoke runs, set `limit_train_samples` and `limit_eval_samples`
inside `configs/bert.yaml`, or use the ready-made smoke config:

```bash
python scripts/train_transformer.py --config configs/bert_smoke.yaml
```

## Metrics

Classification metrics:

- accuracy
- macro-F1
- weighted-F1
- top-3 accuracy
- confusion matrix
- per-class precision, recall, and F1

Business metrics:

- critical intent recall
- critical false negative rate
- uncertain case rate
- confidence-threshold coverage
- p50/p95 latency when latency data is available

Critical intents:

```text
lost_or_stolen_card
compromised_card
cash_withdrawal_not_recognised
direct_debit_payment_not_recognised
card_payment_not_recognised
verify_source_of_funds
unable_to_verify_identity
```

Results table template:

| Model | Accuracy | Macro-F1 | Critical Recall | Top-3 Acc | p95 Latency |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | 0.858 | 0.857 | 0.807 | 0.956 | n/a |
| DistilBERT, 3 epochs | 0.840 | 0.830 | 0.789 | 0.955 | fill after API benchmark |
| DistilBERT, 10 epochs | 0.923 | 0.923 | 0.929 | 0.976 | fill after API benchmark |

## Qualitative Error Analysis

On the BANKING77 test set, the 10-epoch transformer fixes many baseline errors:
276 examples where DistilBERT is correct and the baseline is wrong, versus 76
examples where the baseline is correct and DistilBERT is wrong. Both models miss
162 examples.

Some of them Transformer model errors are close like (4) or just unlucky in the ambigous situations like (5), however some of them (8, 9) demonstrate there is definitely possiblity for improvement.

Representative test-set examples:

| # | Case | Text | True intent | Baseline prediction | Transformer prediction | Takeaway |
|---:|---|---|---|---|---|---|
| 1 | Transformer wins | "There is an ATM withdrawl in the app I don't recognize." | `cash_withdrawal_not_recognised` | `card_payment_not_recognised` | `cash_withdrawal_not_recognised` | Transformer handles the ATM/cash context better. |
| 2 | Transformer wins | "I can't verify my identity." | `unable_to_verify_identity` | `verify_my_identity` | `unable_to_verify_identity` | Transformer separates inability from a generic verification request. |
| 3 | Transformer wins | "My bags were stolen. I need a new card but need to cancel the stolen one." | `lost_or_stolen_card` | `cancel_transfer` | `lost_or_stolen_card` | Transformer catches the banking risk intent despite cancellation wording. |
| 4 | Baseline wins | "How do I reset my PIN?" | `pin_blocked` | `pin_blocked` | `change_pin` | Keyword matching helps when labels are lexically close. |
| 5 | Baseline wins | "What happened to my top-up?" | `top_up_reverted` | `top_up_reverted` | `pending_top_up` | Transformer can over-interpret ambiguous status questions. |
| 6 | Baseline wins | "Can you freeze my account? I just saw there are transactions on my account that I don't recognize." | `card_payment_not_recognised` | `card_payment_not_recognised` | `compromised_card` | Both are risk-related, but the transformer routes to the broader fraud intent. |
| 7 | Both fail | "what is this charge on my account" | `direct_debit_payment_not_recognised` | `extra_charge_on_statement` | `extra_charge_on_statement` | The text is too generic without payment-channel context. |
| 8 | Both fail | "How do I freeze my account?" | `compromised_card` | `terminate_account` | `terminate_account` | "Freeze account" is underspecified and overlaps with account closure language. |
| 9 | Both fail | "I cannot find my credit card." | `lost_or_stolen_card` | `topping_up_by_card` | `topping_up_by_card` | Short card-related texts remain brittle and need better coverage. |

## Evaluation

Evaluate the model configured in `configs/inference.yaml`:

```bash
python scripts/evaluate_model.py --config configs/inference.yaml
```

By default, inference config points to the sklearn baseline. To evaluate the
transformer checkpoint, set:

```yaml
model:
  type: transformer
  checkpoint_dir: artifacts/transformer/checkpoint
```

Or use the ready-made 10-epoch transformer inference config:

```bash
python scripts/evaluate_model.py --config configs/inference_transformer.yaml
python scripts/serve.py --config configs/inference_transformer.yaml
```

Error analysis files include:

```text
text,true_label,predicted_label,confidence,is_critical,error_type
```

Dangerous errors are marked as `critical_missed` when a critical true intent is
predicted as a non-critical class.

## API

Start the service:

```bash
python scripts/serve.py --config configs/inference.yaml
```

Endpoints:

```text
GET /health
POST /predict
POST /predict-batch
GET /metrics
```

Example:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "My card was stolen yesterday and I need to block it", "top_k": 3}'
```

## Monitoring

Request logs are written as JSONL. Raw text is not stored; only a SHA-256 hash is
kept.

```json
{
  "timestamp": "2026-06-25T12:00:00+00:00",
  "text_hash": "abc123",
  "predicted_intent": "lost_or_stolen_card",
  "confidence": 0.97,
  "is_critical": true,
  "is_uncertain": false,
  "latency_ms": 18.4
}
```

`GET /metrics` returns request count, mean confidence, uncertain rate, intent
distribution, p50/p95 latency, and a simple drift report against the training
intent distribution when `dataset_report.json` exists.

## Tests and Quality

```bash
pytest
ruff check .
```

The test suite covers preprocessing, label mapping, business metrics, predictor
output formatting, and FastAPI endpoints with a mocked predictor.

## Docker

Build:

```bash
docker build -t banknlp-lab .
```

Run after mounting local data/artifacts:

```bash
docker run --rm -p 8000:8000 \
  -v "$PWD/data:/app/data" \
  -v "$PWD/artifacts:/app/artifacts" \
  banknlp-lab
```

Docker is CPU-oriented for portability. MPS acceleration is intended for local
macOS runs outside Docker.

## Possible Future Improvementes

- Semantic search for similar customer requests.
- RAG-lite suggestions for support operators.
- Temperature scaling for calibration.
- Distillation into a smaller inference model.
- Batch inference on CFPB complaints.
- Streamlit monitoring dashboard.