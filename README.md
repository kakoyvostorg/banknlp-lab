# BankNLP Reliability Lab

[English](README.en.md) · [Полный отчёт](report/REPORT_RU.md) · [Full report](report/REPORT_EN.md)

Исследовательский проект по классификации 77 банковских интентов: full fine-tuning, LoRA, компактный student, knowledge distillation, calibration, selective routing, OOD, robustness и latency на NVIDIA T4.

## Главное за 60 секунд

- **LoRA — лучший итоговый вариант:** test macro-F1 **91.96%**, против **91.69%** у full fine-tuning, при **1.18%** обучаемых параметров.
- **BERT-tiny:** test macro-F1 **72.27%**, модель в **15.2×** меньше и batch-1 p95 на T4 примерно в **2.6×** быстрее teacher.
- **KD не помог:** tuned KD получил **56.81%** — отрицательная абляция сохранена и объяснена, а не скрыта.
- Temperature scaling уменьшил ECE LoRA с **3.11%** до **1.02%**.
- CLINC OOS: calibrated energy AUROC **98.26%**; при validation-fitted пороге test ID coverage **94.90%**.
- Каждый frozen checkpoint был оценён на official test один раз после заморозки; последующие robustness/confusion reads записаны в audit ledger.

![Quality comparison](report/figures/quality_validation_test.png)

## Итоговая таблица

| Model               | Val macro-F1   | Test macro-F1   | Test accuracy   | Critical recall   | Parameters   | Trainable   |   Checkpoint MB | T4 p95 b1, ms   |
|:--------------------|:---------------|:----------------|:----------------|:------------------|:-------------|:------------|----------------:|:----------------|
| TF-IDF + LogReg     | 85.10%         | 85.19%          | 85.29%          | 81.07%            | 0.74M        | 100.00%     |             6   | pending         |
| DistilBERT full     | 93.11%         | 91.69%          | 91.69%          | 90.36%            | 67.01M       | 100.00%     |           256.6 | 4.16            |
| DistilBERT LoRA r=8 | 93.08%         | 91.96%          | 91.95%          | 88.57%            | 67.81M       | 1.18%       |             4   | 5.44            |
| BERT-tiny plain     | 74.09%         | 72.27%          | 74.84%          | 64.29%            | 4.40M        | 100.00%     |            17.7 | 1.61            |
| BERT-tiny KD        | 58.44%         | 56.81%          | 61.88%          | 41.43%            | 4.40M        | 100.00%     |            17.7 | pending         |

> LoRA checkpoint содержит только adapter; для serving также нужен зафиксированный DistilBERT backbone. Все T4 latency включают токенизацию.

## Что здесь проверяется

1. Качество и стоимость full fine-tuning против LoRA.
2. Компромисс качества/latency у BERT-tiny.
3. Помогает ли logit distillation при неизменной student-архитектуре.
4. Calibration и две validation-fitted selective policies.
5. Far-OOD на CLINC OOS и deterministic robustness suite из 12 320 примеров.
6. Hard-confusion анализ с качественными примерами ошибок.

![Quality vs parameters](report/figures/quality_vs_parameters.png)

## Репликация

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python scripts/build_interview_report.py
```

Точные dataset/model revisions, split seed, search space и final selection находятся в [`configs/reliability`](configs/reliability). Большие checkpoints и исходные данные намеренно не хранятся в Git.

## Навигация

- [Полный русский отчёт](report/REPORT_RU.md)
- [Full English report](report/REPORT_EN.md)
- [Машиночитаемые таблицы](report/data)
- [Конфигурация финального выбора](configs/reliability/final_selection.yaml)
- [Экспериментальный протокол](configs/reliability/protocol.yaml)
- [DataSphere jobs](jobs)
