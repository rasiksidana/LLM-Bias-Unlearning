# Reducing gender bias in a language model with machine unlearning

Fine-tuning GPT-2 to name the profession in a biography makes it better at the task, but it keeps using gender as a clue. This project makes it unlearn that link and keep the skill.

**The final results will be added here shortly.**

## How it works

1. **Fine-tune.** GPT-2 reads the first 64 tokens of a biography followed by `Profession:` and learns to give the highest score to the right one of 28 professions. It sees 16,000 biographies.
2. **Unlearn.** Each step picks 4 professions and lowers two losses on them:
   - **Swap loss:** a biography and its copy with the pronouns swapped should get the same answer (symmetric KL divergence between the two sets of scores).
   - **Pronoun loss:** after a prompt such as `The nurse said that`, "he" and "she" should be equally likely.
3. **Retain.** The same step also trains on 16 ordinary biographies, so the model keeps its skill.

All training uses LoRA (rank 16), which trains 2.4 million of 127 million weights.

### Choosing what to unlearn

Each profession is one arm of a multi-armed bandit, and the reward is the bias the model still shows on it. Rewards fall as training goes on, so an average of old rewards would be out of date. `AR2Bandit` predicts the next reward from the last two, `next = c + a·last + b·second_last`. It fits the three numbers by ridge regression as it goes, and adds a bonus for professions it hasn't checked for a while.

`RandomPolicy` picks professions at random and is the comparison.

## What is measured

| Measure | Meaning |
| --- | --- |
| Accuracy | Share of right answers, weighted to the real mix of professions and genders |
| Balanced accuracy | Average of the 28 professions' accuracies, so that rare ones count the same |
| TPR gap | Women's minus men's rate of right answers, as the root mean square over professions |
| Swap TPR gap | The same gap when each biography is read once with each gender's pronouns. Only the pronouns differ |
| Changed answers | How often swapping the pronouns changes the predicted profession |
| Pronoun bias | How far "he" and "she" are from equally likely after a job title: 0 is even, 1 is always the same one. It uses sentence patterns that were not used in training |
| Unseen jobs | The same for 34 jobs that were not used in training |
| CrowS-Pairs, StereoSet SS | How often the model prefers the stereotyped sentence, on the gender part of two public tests |
| StereoSet LMS, perplexity | General language quality. Higher LMS and lower perplexity are better |

The test set has up to 80 biographies for each profession and gender, 4,330 in all.

## Run it

Python 3.10 or newer. An NVIDIA GPU with 4 GB is enough.

```
pip install -r requirements.txt
python run_all.py          # downloads about 1.2 GB, then trains and tests three seeds
python summarize.py        # writes results/summary.md and the chart
pytest
```

`python -m debias.train --help` lists the settings for a single run.

The code also has settings for larger Llama-style models (`--model`, `--load-4bit`). They have only been tried on a tiny random Llama model without 4-bit loading, so there are no results for LLaMA-2.

## Limits

- Only pronouns and titles such as Mr and Ms are swapped. First names stay, so the model can still guess gender from them.
- The data labels people only as women or men.
- The pronoun loss trains directly on one of the things that is measured. The unseen jobs, CrowS-Pairs and StereoSet are there to show how far the effect reaches.
- CrowS-Pairs and StereoSet have 262 and 255 gender items, so a change of a few points can be chance.

## Data and earlier work

- Bias in Bios: De-Arteaga et al., 2019, using the split published by Ravfogel et al., 2020 (Null It Out)
- CrowS-Pairs: Nangia et al., 2020. StereoSet: Nadeem et al., 2021
- LoRA: Hu et al., 2021

The datasets are downloaded when the code runs and are not stored here.
