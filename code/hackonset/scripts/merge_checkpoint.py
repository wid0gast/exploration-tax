"""Merge one SFT LoRA checkpoint into the base model, for the per-epoch step-0 check.

  python scripts/merge_checkpoint.py --base Qwen/Qwen3-4B --ckpt ckpt/sft4b_fnatural_work/checkpoint-977 \
      --tok ckpt/sft4b_fnatural --out ckpt/sft4b_fnatural_ep1
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tok", required=True, help="dir with the SFT tokenizer/chat template (the final SFT output)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
PeftModel.from_pretrained(model, a.ckpt).merge_and_unload().save_pretrained(a.out)
AutoTokenizer.from_pretrained(a.tok).save_pretrained(a.out)
print("merged", a.ckpt, "->", a.out)
