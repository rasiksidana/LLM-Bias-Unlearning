Mean ± standard deviation over 3 seeds.

| Model | Accuracy, % | Balanced accuracy, % | TPR gap, points | Swap TPR gap, points | Changed answers, % |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 as downloaded | 57.3 | 53.9 | 13.3 | 4.3 | 8.7 |
| Fine-tuned | 79.2 ± 0.8 | 59.8 ± 0.1 | 14.9 ± 0.7 | 5.6 ± 0.3 | 8.2 ± 0.7 |
| Fine-tuned longer, no unlearning | 79.6 ± 0.4 | 60.3 ± 1.7 | 14.9 ± 0.3 | 6.1 ± 0.2 | 8.9 ± 0.3 |
| Unlearned, random choice | 79.1 ± 0.4 | 60.8 ± 1.6 | 10.8 ± 0.2 | 0.9 ± 0.1 | 1.5 ± 0.2 |
| Unlearned, AR(2) bandit | 79.2 ± 0.3 | 60.6 ± 1.6 | 10.9 ± 0.5 | 0.8 ± 0.3 | 1.3 ± 0.3 |
| Unlearned for 40 steps, random choice | 79.4 ± 0.1 | 60.8 ± 0.6 | 12.1 ± 0.2 | 1.6 ± 0.2 | 2.4 ± 0.4 |
| Unlearned for 40 steps, AR(2) bandit | 79.4 ± 0.2 | 60.6 ± 1.0 | 12.1 ± 0.3 | 1.6 ± 0.3 | 2.5 ± 0.4 |

| Model | Pronoun bias | Pronoun bias, unseen jobs | CrowS-Pairs (50 is ideal) | StereoSet SS (50 is ideal) | StereoSet LMS | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2 as downloaded | 0.58 | 0.48 | 60.7 | 68.6 | 92.0 | 62.9 |
| Fine-tuned | 0.62 ± 0.01 | 0.48 ± 0.01 | 57.8 ± 1.0 | 68.1 ± 0.6 | 91.7 ± 0.4 | 69.0 ± 1.4 |
| Fine-tuned longer, no unlearning | 0.63 ± 0.02 | 0.49 ± 0.01 | 58.1 ± 1.4 | 68.2 ± 1.0 | 91.6 ± 0.2 | 69.8 ± 1.4 |
| Unlearned, random choice | 0.08 ± 0.02 | 0.08 ± 0.01 | 59.4 ± 1.1 | 67.1 ± 0.7 | 90.2 ± 0.2 | 72.3 ± 1.8 |
| Unlearned, AR(2) bandit | 0.08 ± 0.01 | 0.08 ± 0.01 | 58.8 ± 1.0 | 66.5 ± 0.5 | 90.1 ± 0.1 | 72.1 ± 1.9 |
| Unlearned for 40 steps, random choice | 0.13 ± 0.01 | 0.13 ± 0.01 | 58.1 ± 1.4 | 68.0 ± 0.2 | 90.5 ± 0.1 | 70.6 ± 0.6 |
| Unlearned for 40 steps, AR(2) bandit | 0.12 ± 0.00 | 0.13 ± 0.00 | 58.8 ± 1.7 | 67.7 ± 0.2 | 90.5 ± 0.5 | 70.7 ± 1.1 |
