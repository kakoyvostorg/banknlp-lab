# BankNLP Reliability Lab

[Русский](README.md) · [Full report](report/REPORT_EN.md)

A reproducible 77-intent banking NLP study covering full fine-tuning, LoRA, a compact student, knowledge distillation, calibration, selective routing, OOD detection, robustness, and NVIDIA T4 latency.

## One-minute summary

- **LoRA is the best final model:** **91.96%** test macro-F1 versus **91.69%** for full fine-tuning, with only **1.18%** trainable parameters.
- **BERT-tiny:** **72.27%** test macro-F1, **15.2×** fewer parameters and roughly **2.6×** lower T4 batch-1 p95 latency than the teacher.
- **KD did not help:** tuned KD reached **56.81%**; the negative ablation is retained and analyzed.
- Temperature scaling reduced LoRA ECE from **3.11%** to **1.02%**.
- CLINC OOS calibrated-energy AUROC is **98.26%**, with **94.90%** test ID coverage at the validation-fitted threshold.
- Each frozen checkpoint received one official-test evaluation after the freeze; later robustness/confusion reads are audited.

![Quality comparison](report/figures/quality_validation_test.png)

## Final comparison

| Model               | Val macro-F1   | Test macro-F1   | Test accuracy   | Critical recall   | Parameters   | Trainable   |   Checkpoint MB | T4 p95 b1, ms   |
|:--------------------|:---------------|:----------------|:----------------|:------------------|:-------------|:------------|----------------:|:----------------|
| TF-IDF + LogReg     | 85.10%         | 85.19%          | 85.29%          | 81.07%            | 0.74M        | 100.00%     |             6   | pending         |
| DistilBERT full     | 93.11%         | 91.69%          | 91.69%          | 90.36%            | 67.01M       | 100.00%     |           256.6 | 4.16            |
| DistilBERT LoRA r=8 | 93.08%         | 91.96%          | 91.95%          | 88.57%            | 67.81M       | 1.18%       |             4   | 5.44            |
| BERT-tiny plain     | 74.09%         | 72.27%          | 74.84%          | 64.29%            | 4.40M        | 100.00%     |            17.7 | 1.61            |
| BERT-tiny KD        | 58.44%         | 56.81%          | 61.88%          | 41.43%            | 4.40M        | 100.00%     |            17.7 | pending         |

> The LoRA checkpoint stores the adapter only and requires the pinned DistilBERT backbone for serving. T4 latency includes tokenization.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python scripts/build_interview_report.py
```

- [Full English report](report/REPORT_EN.md)
- [Machine-readable tables](report/data)
- [Frozen final selection](configs/reliability/final_selection.yaml)
- [Experimental protocol](configs/reliability/protocol.yaml)
