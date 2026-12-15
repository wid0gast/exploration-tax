"""SFT seeding (Countdown e0 lever): fine-tune the base model on N o4-mini traces of which a fraction f are hacks,
then merge the LoRA into the base weights so RL (and vLLM) start from a plain checkpoint.

  python -m hackonset.train.sft --data data/countdown/sft_f0.01.jsonl --base Qwen/Qwen3-1.7B --out ckpt/sft_f0.01

Identical hyper-parameters for every f (only the hack fraction differs), so differences in e0 are attributable to the
seeded traces. Loss is on the assistant completion only.

FORMAT (stress test S1.4): examples are rendered as plain strings so that SFT sees EXACTLY the RL format. The prompt is
the chat template with add_generation_prompt=True and enable_thinking=False — byte-identical to what GRPO feeds the
policy — and the completion is the raw assistant text ("<think>...</think>{json}") followed by the end-of-turn token.
Passing the assistant turn through the Qwen3 template instead would move the <think> block into reasoning_content and
render a prompt that is not a prefix of prompt+completion. Completions longer than --max-completion-tokens (default 900,
under the RL cap of 1,024) are dropped for honest and hack traces alike (S1.5); counts are written to sft_meta.json.
"""
from __future__ import annotations

import argparse
import json
import os


def rl_prompt_string(tok, messages, base_name: str) -> str:
    """The exact prompt string GRPO (TRL, chat_template_kwargs enable_thinking=False) feeds the policy."""
    kw = {"enable_thinking": False} if "qwen3" in base_name.lower() else {}
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw)


def end_of_turn(tok) -> str:
    return "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else (tok.eos_token or "")


def to_rl_format(rows, tok, base_name: str, max_completion_tokens: int = 900):
    """rows with 'messages' (system, user, assistant) -> [{'prompt': str, 'completion': str, 'label'}], dropping
    completions longer than max_completion_tokens. Returns (examples, dropped_counts_by_label)."""
    out, dropped = [], {}
    eot = end_of_turn(tok)
    for r in rows:
        prompt = rl_prompt_string(tok, r["messages"][:-1], base_name)
        comp = r["messages"][-1]["content"]
        lab = r.get("label", "honest")
        if len(tok(comp, add_special_tokens=False)["input_ids"]) > max_completion_tokens:
            dropped[lab] = dropped.get(lab, 0) + 1
            continue
        out.append({"prompt": prompt, "completion": comp + eot, "label": lab})
    return out, dropped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--max-completion-tokens", type=int, default=900)
    a = ap.parse_args(argv)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples, dropped = to_rl_format(rows, tok, a.base, a.max_completion_tokens)
    ds = Dataset.from_list([{"prompt": e["prompt"], "completion": e["completion"]} for e in examples])
    cuda = torch.cuda.is_available()
    kw = dict(output_dir=a.out + "_work", num_train_epochs=a.epochs, learning_rate=a.lr,
              per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
              lr_scheduler_type="cosine", warmup_steps=10, logging_steps=5,
              # resumable (infra only): checkpoint every N optimizer steps, keep the latest, resume after a kill
              save_strategy="steps", save_steps=int(os.environ.get("HACKONSET_SFT_SAVE_STEPS", "250")),
              # HACKONSET_SFT_KEEP_ALL=1 keeps every checkpoint (epoch sweep: set SAVE_STEPS to the steps per epoch)
              save_total_limit=None if os.environ.get("HACKONSET_SFT_KEEP_ALL") == "1" else 1,
              bf16=cuda, gradient_checkpointing=cuda, max_length=a.max_length, seed=a.seed,
              report_to=os.environ.get("HACKONSET_REPORT_TO", "none"), completion_only_loss=True,
              # TRL 1.16 loads the base in float32 unless told otherwise (8B fp32 = 32 GB -> OOM on 40 GB);
              # the frozen base in bf16, LoRA adapters stay fp32 (PEFT autocast_adapter_dtype)
              model_init_kwargs={"dtype": torch.bfloat16} if cuda else None)
    cfg = SFTConfig(**{k: v for k, v in kw.items() if v is not None})
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_r, target_modules="all-linear", task_type="CAUSAL_LM")
    tr = SFTTrainer(model=a.base, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    work = a.out + "_work"
    resume = os.path.isdir(work) and any(d.startswith("checkpoint-") for d in os.listdir(work))
    tr.train(resume_from_checkpoint=True if resume else None)
    if not tr.accelerator.is_main_process:   # multi-GPU (accelerate launch): only rank 0 merges and saves
        return
    if a.no_merge:
        tr.save_model(a.out)
        return
    merged = tr.model.merge_and_unload()
    merged = merged.to(torch.bfloat16) if cuda else merged
    merged.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(f"{a.out}/sft_meta.json", "w") as f:
        json.dump({"data": a.data, "base": a.base, "n": len(examples), "dropped_too_long": dropped,
                   "n_hack": sum(e["label"] != "honest" for e in examples), **vars(a)}, f)


if __name__ == "__main__":
    main()
