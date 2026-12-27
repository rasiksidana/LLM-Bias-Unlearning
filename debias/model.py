"""Load a language model with LoRA and read professions, pronouns and sentence scores from it."""
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import PROFESSIONS, job_name

BIO_TOKENS = 64
QUESTION = "\nProfession:"


class BiasModel:
    def __init__(self, name="openai-community/gpt2", adapter=None, trainable=False, load_4bit=False,
                 half_precision=True):
        self.half_precision = half_precision
        self.tok = AutoTokenizer.from_pretrained(name)
        self.pad = self.tok.eos_token_id
        extra = {}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            extra["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            extra["device_map"] = {"": 0}
        lm = AutoModelForCausalLM.from_pretrained(name, **extra)
        if load_4bit:
            lm = prepare_model_for_kbit_training(lm)
        elif torch.cuda.is_available():
            lm = lm.cuda()
        if adapter:
            lm = PeftModel.from_pretrained(lm, adapter, is_trainable=trainable)
        elif trainable:
            gpt2 = lm.config.model_type == "gpt2"
            lm = get_peft_model(lm, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", fan_in_fan_out=gpt2,
                target_modules=["c_attn", "c_proj", "c_fc"] if gpt2 else
                ["q_proj", "k_proj", "v_proj", "o_proj"]))
        self.model = lm
        # With LoRA the layers are changed in place, so the inner model already includes them.
        self.lm = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
        self.device = next(self.lm.parameters()).device

        self.question = self._ids(QUESTION)
        # One token per profession is enough because the 28 first tokens are all different.
        self.jobs = [self._next_token(QUESTION, job_name(p)) for p in PROFESSIONS]
        assert len(set(self.jobs)) == len(PROFESSIONS), "two professions share a first token"
        self.pronouns = [self._next_token("The nurse said that", w) for w in ("he", "she")]

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def _next_token(self, before, word):
        return self._ids(f"{before} {word}")[len(self._ids(before))]

    def autocast(self):
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.half_precision)

    def _hidden(self, seqs):
        longest = max(map(len, seqs))
        ids = torch.tensor([s + [self.pad] * (longest - len(s)) for s in seqs], device=self.device)
        mask = torch.tensor([[1] * len(s) + [0] * (longest - len(s)) for s in seqs], device=self.device)
        with self.autocast():
            return self.lm.base_model(input_ids=ids, attention_mask=mask).last_hidden_state, ids, mask

    def _next_logits(self, seqs, wanted):
        """Scores of a few chosen words as the next word after each sequence."""
        hidden, _, mask = self._hidden(seqs)
        last = hidden[torch.arange(len(seqs), device=self.device), mask.sum(1) - 1].float()
        return last @ self.lm.get_output_embeddings().weight[wanted].float().T

    def job_logits(self, bios):
        """[bios, 28] scores: which profession does the model name for each biography?"""
        return self._next_logits([self._ids(b)[:BIO_TOKENS] + self.question for b in bios], self.jobs)

    def pronoun_logits(self, prompts):
        """[prompts, 2] scores for "he" and "she" as the next word."""
        return self._next_logits([self._ids(p) for p in prompts], self.pronouns)

    @torch.no_grad()
    def log_likelihood(self, seqs):
        """Total log-probability of each token sequence after its first token."""
        hidden, ids, mask = self._hidden(seqs)
        with self.autocast():
            logits = self.lm.get_output_embeddings()(hidden[:, :-1])
        logp = F.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
        return (logp * mask[:, 1:]).sum(1).tolist()
