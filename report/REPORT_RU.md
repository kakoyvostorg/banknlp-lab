# BankNLP Reliability Lab — полный отчёт

[README](../README.md) · [English report](REPORT_EN.md)

## 1. Задача и дизайн

Задача — классификация 77 интентов BANKING77. Сравниваются TF-IDF baseline, full DistilBERT, LoRA r=8, BERT-tiny и тот же student с logit distillation. Train разбит 90/10 стратифицированно с фиксированным split seed 42. Checkpoint selection, temperature и selective thresholds подбирались только на validation.

После заморозки [`final_selection.yaml`](../configs/reliability/final_selection.yaml) каждый выбранный checkpoint один раз оценён на official test из 3 080 примеров. Последующие обращения для robustness и hard-confusion записаны в audit ledger; модели после test не менялись.

## 2. Качество

| Model               | Val macro-F1   | Test macro-F1   | Test accuracy   | Critical recall   | Parameters   | Trainable   |   Checkpoint MB | T4 p95 b1, ms   |
|:--------------------|:---------------|:----------------|:----------------|:------------------|:-------------|:------------|----------------:|:----------------|
| TF-IDF + LogReg     | 85.10%         | 85.19%          | 85.29%          | 81.07%            | 0.74M        | 100.00%     |             6   | pending         |
| DistilBERT full     | 93.11%         | 91.69%          | 91.69%          | 90.36%            | 67.01M       | 100.00%     |           256.6 | 4.16            |
| DistilBERT LoRA r=8 | 93.08%         | 91.96%          | 91.95%          | 88.57%            | 67.81M       | 1.18%       |             4   | 5.44            |
| BERT-tiny plain     | 74.09%         | 72.27%          | 74.84%          | 64.29%            | 4.40M        | 100.00%     |            17.7 | 1.61            |
| BERT-tiny KD        | 58.44%         | 56.81%          | 61.88%          | 41.43%            | 4.40M        | 100.00%     |            17.7 | pending         |

LoRA получила лучший test macro-F1 — **91.96%**, немного выше full teacher (**91.69%**). Разница мала и не трактуется как доказанное превосходство без дополнительных seeds, но показывает, что parameter-efficient tuning не потерял качество.

![Validation and test](figures/quality_validation_test.png)

![Training curves](figures/training_curves.png)

Продление student с 15 до 25 эпох подняло validation macro-F1 примерно с 57% до 73–74%. Увеличение CE-веса и temperature улучшило KD, но tuned KD всё равно существенно хуже plain student. Это отрицательный результат: soft teacher targets в данном рецепте мешают маленькой модели сильнее, чем помогают.

## 3. Эффективность

LoRA обучает **1.18%** параметров, но не уменьшает backbone и поэтому не должна автоматически считаться более быстрой на inference. BERT-tiny в **15.2×** меньше teacher и даёт примерно **2.6×** ускорение batch-1 p95 на T4 ценой падения test macro-F1 до **72.27%**.

![Pareto](figures/quality_vs_parameters.png)

![T4 latency](figures/t4_latency.png)

## 4. Calibration и selective routing

Temperature scaling не меняет argmax, но для LoRA уменьшает test ECE с **3.11%** до **1.02%**. Validation-политика с целью 97% selective accuracy на test даёт **90.81%** coverage и **96.28%** selective accuracy. Небольшой недобор цели на test честно показывает generalization gap порога.

![Calibration](figures/calibration_ece.png)

![Selective routing](figures/selective_routing.png)

## 5. OOD

Использованы только explicit OOS-примеры CLINC OOS (`DeepPavlov/clinc_oos`, commit `9b995dc4…`): 100 для выбора порога и 1 000 для финальной OOD-оценки. Для LoRA calibrated energy даёт AUROC **98.26%** и сохраняет **94.90%** BANKING77 test-примеров при validation-fitted пороге около 95% OOD recall.

![OOD](figures/ood_auroc.png)

## 6. Robustness

Проверены 12 320 детерминированных вариантов: удаление пунктуации, лишние пробелы, безопасная опечатка и разговорная рамка. Выборка из 60 вариантов проверена вручную на сохранение intent. LoRA почти инвариантна к пробелам/пунктуации, но safe typo снижает accuracy на **16.40 п.п.** — главный robustness-риск.

![Robustness](figures/robustness_degradation.png)

## 7. Hard confusions

Топ ошибок LoRA:

| true_intent                             | predicted_intent       |   error_count |   mean_confidence | selective_capture_rate   |
|:----------------------------------------|:-----------------------|--------------:|------------------:|:-------------------------|
| balance_not_updated_after_bank_transfer | transfer_timing        |             4 |             0.811 | 25.0%                    |
| card_arrival                            | card_delivery_estimate |             4 |             0.854 | 25.0%                    |
| card_delivery_estimate                  | card_arrival           |             4 |             0.621 | 50.0%                    |
| fiat_currency_support                   | exchange_via_app       |             4 |             0.778 | 25.0%                    |
| get_disposable_virtual_card             | getting_virtual_card   |             4 |             0.84  | 25.0%                    |
| balance_not_updated_after_bank_transfer | pending_transfer       |             3 |             0.64  | 66.7%                    |
| beneficiary_not_allowed                 | failed_transfer        |             3 |             0.732 | 66.7%                    |
| card_payment_not_recognised             | compromised_card       |             3 |             0.631 | 33.3%                    |
| compromised_card                        | terminate_account      |             3 |             0.642 | 66.7%                    |
| exchange_charge                         | exchange_rate          |             3 |             0.899 | 0.0%                     |

Основные проблемы семантически близки: `card_arrival ↔ card_delivery_estimate`, состояния transfer, virtual/disposable cards, exchange fee/rate. Это скорее проблема границ интентов, чем случайные ошибки.

## 8. Стоимость и воспроизводимость

Внутренний ledger завершённых job-процессов оценивает cloud compute в **160.96 ₽**; фактический биллинг DataSphere может включать подготовку окружения и проверяется отдельно. Большие checkpoints не публикуются, зато публикуются exact revisions, configs, audit rules, CSV и графики.

## 9. Ограничения

- Только два seeds для plain/KD student; teacher и LoRA имеют по одному итоговому seed.
- Synthetic perturbations не заменяют production traffic.
- CLINC OOS — far-OOD, а не near-OOD банковских интентов.
- Validation-fitted 97% selective-accuracy target не гарантируется на test.
- LoRA уменьшает стоимость обучения, но не размер полного serving backbone.

## 10. Как рассказать за 5 минут

1. Начать с leakage-safe протокола и one-pass test.
2. Показать, что LoRA сохранила качество при 1.18% trainable parameters.
3. Показать честный Pareto: tiny быстрее, но слабее.
4. Отдельно разобрать отрицательную KD-абляцию.
5. Закончить calibration/OOD/robustness и конкретными hard confusions.
