"""Frozen Llama family hosts with Broca graft slots (final hidden + logits).

Loads ``meta-llama/Llama-3.2-1B-Instruct`` via Hugging Face transformers. Gated
checkpoints typically need ``HF_TOKEN`` or ``huggingface-cli login``.
"""

from __future__ import annotations

import contextlib
import os
import types
from typing import Any, Dict, Iterator, Optional

import torch
import torch.nn as nn

from .device_utils import inference_dtype, pick_torch_device
from .hf_tokenizer_compat import HuggingFaceBrocaTokenizer
from .host import freeze_module


class LlamaBrocaHost(nn.Module):
    """Broca-compatible host wrapping ``transformers.LlamaForCausalLM``.

    Mirrors ``TinyCausalTransformer`` graft API: ``add_graft``, ``grafts_enabled``, ``forward``.
    Grafts operate on normalized hidden states immediately before ``lm_head``.
    """

    def __init__(self, causal_lm: Any) -> None:
        super().__init__()
        self.llm = causal_lm
        freeze_module(self.llm)
        cfg = causal_lm.config
        self.cfg = types.SimpleNamespace(
            d_model=int(cfg.hidden_size),
            max_seq_len=int(getattr(cfg, "max_position_embeddings", 8192)),
        )
        self.grafts = nn.ModuleDict()
        self._grafts_enabled = True

    @staticmethod
    def _slot_key(slot: str) -> str:
        return slot.replace(".", "__")

    @property
    def lm_head(self) -> nn.Linear:
        return self.llm.lm_head

    @property
    def config(self) -> Any:
        return self.llm.config

    @property
    def name_or_path(self) -> str:
        return getattr(self.llm, "name_or_path", "")

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate to HF LM so ``lm_eval`` generation-based tasks align with causal LM semantics."""

        return self.llm.generate(*args, **kwargs)

    def add_graft(self, slot: str, graft: nn.Module) -> None:
        key = self._slot_key(slot)
        if key not in self.grafts:
            self.grafts[key] = nn.ModuleList()
        self.grafts[key].append(graft)
        setattr(graft, "slot", slot)

    @contextlib.contextmanager
    def grafts_enabled(self, enabled: bool) -> Iterator[None]:
        old = self._grafts_enabled
        self._grafts_enabled = bool(enabled)
        try:
            yield
        finally:
            self._grafts_enabled = old

    def graft_report(self) -> str:
        lines: list[str] = []
        for key, modules in self.grafts.items():
            slot = key.replace("__", ".")
            for i, module in enumerate(modules):
                total = sum(p.numel() for p in module.parameters())
                trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
                lines.append(f"{slot}[{i}]: {module.__class__.__name__} params={total} trainable={trainable}")
        return "\n".join(lines) if lines else "<no grafts>"

    def _apply_grafts(self, slot: str, x: torch.Tensor, state: dict, cache: Optional[Dict[str, torch.Tensor]]) -> torch.Tensor:
        if cache is not None:
            cache[f"{slot}.pre"] = x.detach().clone()
        key = self._slot_key(slot)
        if self._grafts_enabled and key in self.grafts:
            for graft in self.grafts[key]:
                x = graft(x, state)
        if cache is not None:
            cache[f"{slot}.post"] = x.detach().clone()
        return x

    def forward(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        extra_state: Optional[dict] = None,
        return_cache: bool = False,
    ):
        if idx.ndim != 2:
            raise ValueError("idx must have shape [batch, seq]")
        _, seq_len = idx.shape
        cfg_max = int(getattr(self.cfg, "max_seq_len", 8192))
        if seq_len > cfg_max:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {cfg_max}")
        if attention_mask is None:
            mask = torch.ones_like(idx, dtype=torch.bool)
        else:
            mask = attention_mask.bool()
        last_indices = mask.long().sum(dim=1).clamp_min(1) - 1
        attn = mask.long()

        tokenizer = None
        if extra_state:
            tokenizer = extra_state.get("tokenizer")
        state: dict[str, Any] = {
            "model": self,
            "tokenizer": tokenizer,
            "attention_mask": mask,
            "token_ids": idx,
            "last_indices": last_indices,
        }
        if extra_state:
            state.update(extra_state)

        cache: Optional[Dict[str, torch.Tensor]] = {} if return_cache else None

        lm = self.llm
        out = lm.model(input_ids=idx, attention_mask=attn, return_dict=True)
        hidden = out.last_hidden_state
        dtype = lm.lm_head.weight.dtype
        hidden = hidden.to(dtype)
        hidden = self._apply_grafts("final_hidden", hidden, state, cache)
        logits = lm.lm_head(hidden)
        logits = self._apply_grafts("logits", logits, state, cache)

        if return_cache:
            assert cache is not None
            return logits, cache
        return logits


def resolve_hf_hub_token(token: str | bool | None) -> str | bool:
    """Non-empty strings are tokens; omit or use empty string + ``HF_TOKEN`` env; bare ``False`` uses no token."""

    if token is False:
        return False
    if isinstance(token, str):
        ts = token.strip()
        if ts:
            return ts
    env = os.environ.get("HF_TOKEN", "").strip()
    return env if env else True


def load_llama_broca_host(
    model_id: str = "meta-llama/Llama-3.2-1B-Instruct",
    *,
    device: torch.device | str | None = None,
    torch_dtype: torch.dtype | None = None,
    token: str | bool | None = None,
) -> tuple[LlamaBrocaHost, HuggingFaceBrocaTokenizer]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("Llama backend requires transformers; pip install transformers") from e

    dev = device if isinstance(device, torch.device) else pick_torch_device(device)
    tk = resolve_hf_hub_token(token)
    dtype = torch_dtype or inference_dtype(dev)
    attn_impl = "eager" if dev.type == "mps" else "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        token=tk,
        attn_implementation=attn_impl,
    )
    tok_inner = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=tk)
    if getattr(tok_inner, "pad_token_id", None) is None and getattr(tok_inner, "eos_token_id", None) is not None:
        tok_inner.pad_token = tok_inner.eos_token
        tok_inner.pad_token_id = int(tok_inner.eos_token_id)

    wrapper = LlamaBrocaHost(model).to(dev)
    tokenizer = HuggingFaceBrocaTokenizer(tok_inner)
    wrapper.eval()
    return wrapper, tokenizer
