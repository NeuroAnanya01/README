# BCI honesty audit

10 subjects, 450 imagined left/right fist trials. Chance is about 50%.

| Decoder | Split | Mean accuracy | 95% CI |
|---|---|---|---|
| CSP + LDA | random_trials | 58.0% | 48.9% to 67.6% |
| CSP + LDA | unseen_people | 60.2% | 52.4% to 67.6% |
| CSP + LDA | within_person | 62.2% | 53.6% to 72.4% |
| CSP + LDA | **drop: random minus unseen** | **-2.2 points** | -8.9 to 4.7 |
| Tangent space + LR | random_trials | 63.1% | 56.2% to 71.6% |
| Tangent space + LR | unseen_people | 59.1% | 54.2% to 64.2% |
| Tangent space + LR | within_person | 65.1% | 56.7% to 74.7% |
| Tangent space + LR | **drop: random minus unseen** | **4.0 points** | -1.1 to 9.3 |

Intervals resample subjects. Cross-validation folds share training data, so treat them as approximate.
