# Reducing gender bias in a language model with machine unlearning

This project fine-tunes GPT-2 to name the profession in a biography, then unlearns the link it made between gender and profession. LoRA keeps the training small, and an AR(2) multi-armed bandit chooses which professions to unlearn next.

**The results are still being measured and will be added here.**

## Run it

```
pip install -r requirements.txt
python -m debias.data
python -m debias.train finetune --out runs/finetuned
python -m debias.train unlearn --adapter runs/finetuned --policy ar2 --out runs/ar2
python -m debias.evaluate --adapter runs/ar2 --out results/runs/ar2.json
pytest
```
