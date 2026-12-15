"""Audit L1: weight sync to vLLM must not modify the trainer's (bf16) base weights."""
import contextlib
from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from hackonset.train import lora_sync


def _model(dtype):
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2)).to(dtype)
    pm = get_peft_model(m, LoraConfig(r=8, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
    for n, p in pm.named_parameters():   # make the adapter non-trivial (lora_B starts at zero)
        if "lora_" in n:
            p.data = (torch.randn_like(p, dtype=torch.float32) * 0.05).to(p.dtype)
    return pm


def _gen(pm):
    from trl.generation.vllm_generation import VLLMGeneration
    g = SimpleNamespace(model=pm, _dist=SimpleNamespace(is_fsdp=False, is_zero3=False,
                                                       gather_params=lambda ps: contextlib.nullcontext()))
    g._fix_param_name_to_vllm = lambda n, extra_prefixes=None: VLLMGeneration._fix_param_name_to_vllm(g, n, extra_prefixes)
    return g


def test_out_of_place_sync_matches_merge_and_leaves_base_untouched():
    pm = _model(torch.bfloat16)
    before = {n: p.detach().clone() for n, p in pm.named_parameters()}
    ours = dict(lora_sync._merged_params(_gen(pm)))
    for _ in range(50):                       # many syncs: base weights must stay bit-identical
        dict(lora_sync._merged_params(_gen(pm)))
    for n, p in pm.named_parameters():
        assert torch.equal(p, before[n]), n
    # reference: fp32 copy merged in place (exact), names as TRL produces them
    ref = _model(torch.float32)
    for n, p in ref.named_parameters():
        p.data = before[n].float()
    ref.merge_adapter()
    exp = {n.removeprefix("base_model.model.").replace(".base_layer", ""): p.data
           for n, p in ref.named_parameters() if ref.prefix not in n}
    assert set(ours) == set(exp)
    for n in exp:
        assert torch.allclose(ours[n].float(), exp[n].to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2), n


def test_install_patches_trl():
    from trl.generation.vllm_generation import VLLMGeneration
    lora_sync.install()
    pm = _model(torch.bfloat16)
    g = _gen(pm)
    names = [n for n, _ in VLLMGeneration._iter_named_params(g)]
    assert names and not any("lora_" in n or "base_layer" in n for n in names)
