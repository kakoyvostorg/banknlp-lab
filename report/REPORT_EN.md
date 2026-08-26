# BankNLP Reliability Lab — full report

[README](../README.en.md) · [Русский отчёт](REPORT_RU.md)

## 1. Task and protocol

The task is 77-way BANKING77 intent classification. We compare TF-IDF, fully fine-tuned DistilBERT, LoRA r=8, BERT-tiny, and the same student with logit distillation. The official train set is split 90/10 with stratification and split seed 42. Checkpoint selection, temperature, and selective thresholds use validation only.

After freezing [`final_selection.yaml`](../configs/reliability/final_selection.yaml), each selected checkpoint received one evaluation on the 3,080-example official test. Later robustness and hard-confusion reads are audited; no model was changed afterward.

## 2. Quality

| Model               | Val macro-F1   | Test macro-F1   | Test accuracy   | Critical recall   | Parameters   | Trainable   |   Checkpoint MB | T4 p95 b1, ms   |
|:--------------------|:---------------|:----------------|:----------------|:------------------|:-------------|:------------|----------------:|:----------------|
| TF-IDF + LogReg     | 85.10%         | 85.19%          | 85.29%          | 81.07%            | 0.74M        | 100.00%     |             6   | pending         |
| DistilBERT full     | 93.11%         | 91.69%          | 91.69%          | 90.36%            | 67.01M       | 100.00%     |           256.6 | 4.16            |
| DistilBERT LoRA r=8 | 93.08%         | 91.96%          | 91.95%          | 88.57%            | 67.81M       | 1.18%       |             4   | 5.44            |
| BERT-tiny plain     | 74.09%         | 72.27%          | 74.84%          | 64.29%            | 4.40M        | 100.00%     |            17.7 | 1.61            |
| BERT-tiny KD        | 58.44%         | 56.81%          | 61.88%          | 41.43%            | 4.40M        | 100.00%     |            17.7 | pending         |

LoRA achieved the best test macro-F1 (**91.96%**) versus **91.69%** for full fine-tuning. The small gap is not evidence of superiority without more seeds, but it shows no material quality loss from parameter-efficient tuning.

![Validation and test](figures/quality_validation_test.png)

![Training curves](figures/training_curves.png)

Extending the plain student from 15 to 25 epochs raised validation macro-F1 from roughly 57% to 73–74%. Increasing CE weight and temperature improved KD, yet tuned KD still underperformed the plain student. This negative ablation is retained rather than hidden.

## 3. Efficiency

LoRA trains **1.18%** of parameters but keeps the full backbone, so it should not be presented as an inference speedup. BERT-tiny has **15.2×** fewer parameters and about **2.6×** lower T4 batch-1 p95 latency, at **72.27%** test macro-F1.

![Pareto](figures/quality_vs_parameters.png)

![T4 latency](figures/t4_latency.png)

## 4. Calibration and selective routing

Temperature scaling preserves argmax and reduces LoRA test ECE from **3.11%** to **1.02%**. The validation-fitted 97%-accuracy policy reaches **90.81%** test coverage and **96.28%** selective accuracy, exposing a small threshold generalization gap.

![Calibration](figures/calibration_ece.png)

![Selective routing](figures/selective_routing.png)

## 5. OOD

We use explicit CLINC OOS examples only (`DeepPavlov/clinc_oos`, commit `9b995dc4…`): 100 for threshold selection and 1,000 for final OOD evaluation. LoRA calibrated-energy AUROC is **98.26%**, retaining **94.90%** of BANKING77 test inputs at the validation-fitted operating point near 95% OOD recall.

![OOD](figures/ood_auroc.png)

## 6. Robustness

The suite contains 12,320 deterministic variants: punctuation removal, extra spaces, a protected-word typo, and a conversational frame. A 60-example sample was manually checked for intent preservation. LoRA is nearly invariant to spacing and punctuation, while safe typos reduce accuracy by **16.40 p.p.**

![Robustness](figures/robustness_degradation.png)

## 7. Hard confusions

Top LoRA error pairs:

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

Most failures are semantically adjacent boundaries: card arrival vs delivery estimate, transfer states, virtual vs disposable cards, and exchange fee vs rate.

## 8. Cost and reproducibility

The in-process ledger estimates completed cloud job compute at **160.96 RUB**. DataSphere environment preparation may be billed separately. Checkpoints are excluded from Git, while exact revisions, configs, audit rules, CSV tables, and figures are published.

## 9. Limitations

- Two seeds for plain/KD students; one final seed for teacher and LoRA.
- Synthetic perturbations do not replace production traffic.
- CLINC OOS is far-OOD rather than banking near-OOD.
- A validation-fitted 97% selective-accuracy target is not guaranteed on test.
- LoRA reduces training cost, not full serving footprint.
