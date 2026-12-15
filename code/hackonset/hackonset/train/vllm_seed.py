"""Set the seed of TRL's colocated vLLM engine (C2/I3).

TRL 1.16 builds the engine with `seed=accelerator.process_index // tensor_parallel_size` (trl/generation/vllm_generation.py
:357), i.e. always 0 for our single-process runs, whatever `args.seed` is, and `generation_kwargs={"seed": ...}` would give
every request in a group the same seed (identical completions). Without this patch every branch replicate would sample
the same completions. Only installed for rep > 0; rep 0 keeps TRL's default (engine seed 0).
"""
from __future__ import annotations

_PATCHED = {"orig": None}


def install(seed: int, module=None):
    """Wrap `LLM` in trl.generation.vllm_generation so the engine is built with `seed` (idempotent: re-install replaces)."""
    if module is None:
        import trl.generation.vllm_generation as module
    if _PATCHED["orig"] is None:
        _PATCHED["orig"] = module.LLM
    orig = _PATCHED["orig"]

    def LLM(*args, **kwargs):
        kwargs["seed"] = seed
        return orig(*args, **kwargs)

    module.LLM = LLM
