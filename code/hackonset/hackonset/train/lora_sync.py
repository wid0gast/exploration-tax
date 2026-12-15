"""Out-of-place LoRA weight sync to vLLM (audit L1, Nov 20 2026).

TRL 1.16 syncs a PEFT model by merging the adapter into the base weights in place (`model.merge_adapter()`), reading
them, and unmerging (`model.unmerge_adapter()`). With a bf16 base model (needed for Qwen3-8B on a 40 GB A100), each
merge/unmerge pair rounds the frozen base weights, so they drift a little at every sync. Here each merged weight
W + scale * B @ A is computed in fp32 into a new tensor and cast to the base dtype once. The trainer's weights are
never written, and vLLM receives the same merged weights as before, up to a single rounding.

Used for the single-process, non-FSDP, non-ZeRO-3 path (our setup). Anything else falls back to TRL's original.
"""
from __future__ import annotations

import torch

_PATCHED = {"done": False}


def _merged_params(gen):
    from accelerate.utils import is_peft_model
    from peft.tuners.lora import LoraLayer

    model = gen.model
    loras = {}
    for mname, mod in model.named_modules():
        if isinstance(mod, LoraLayer) and hasattr(mod, "base_layer"):
            assert not getattr(mod, "fan_in_fan_out", False), "fan_in_fan_out LoRA not supported here"
            assert not mod.merged, "adapter unexpectedly merged in place"
            loras[f"{mname}.base_layer.weight"] = mod
    with torch.no_grad():
        for name, param in model.named_parameters():
            if model.prefix in name or "original_module" in name:   # LoRA A/B and modules_to_save originals
                continue
            out = param.data
            mod = loras.get(name)
            if mod is not None:
                delta = torch.zeros_like(param.data, dtype=torch.float32)
                for ad in mod.active_adapters:
                    if ad in mod.lora_A:
                        A = mod.lora_A[ad].weight.float()
                        B = mod.lora_B[ad].weight.float()
                        delta += (B @ A) * float(mod.scaling[ad])
                out = (param.data.float() + delta).to(param.dtype)
            vname = name.removeprefix("base_model.model.").replace(".base_layer", "")
            vname = gen._fix_param_name_to_vllm(vname, extra_prefixes=["modules_to_save.default."])
            yield vname, out


def install():
    """Patch TRL's VLLMGeneration._iter_named_params (idempotent)."""
    if _PATCHED["done"]:
        return
    from accelerate.utils import is_peft_model
    from trl.generation.vllm_generation import VLLMGeneration

    original = VLLMGeneration._iter_named_params

    def _iter_named_params(self):
        dist = getattr(self, "_dist", None)
        simple = dist is not None and not dist.is_fsdp and not dist.is_zero3
        if is_peft_model(self.model) and simple:
            yield from _merged_params(self)
        else:
            yield from original(self)

    VLLMGeneration._iter_named_params = _iter_named_params
    _PATCHED["done"] = True
