"""One independent model, with standard Qwen2 file keys for interoperability.

No library checkpoint is needed to write or read these tensors. Conversion only
changes names and separates fused projections. The tied vocabulary occurs once.
"""

from __future__ import annotations

import json

import torch


def text(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def configs(c, *, chat=False):
    structure = dict(
        architectures=["Qwen2ForCausalLM"],
        model_type="qwen2",
        vocab_size=c["vocab"],
        num_hidden_layers=c["layers"],
        hidden_size=c["d"],
        num_attention_heads=c["heads"],
        head_dim=c["d"] // c["heads"],
        num_key_value_heads=c["kv"],
        intermediate_size=c["inner"],
        hidden_act="silu",
        initializer_range=0.02,
        rope_theta=float(c["theta"]),
        rms_norm_eps=c["eps"],
        tie_word_embeddings=True,
        torch_dtype="bfloat16",
        eos_token_id=0,
        bos_token_id=None,
        use_cache=True,
        attention_dropout=0.0,
        use_sliding_window=False,
        sliding_window=32768,
        max_window_layers=21,
        max_position_embeddings=32768,
    )
    # The plain pretraining archive has reserved markers and no chat template.
    tokens = dict(
        tokenizer_class="PreTrainedTokenizerFast",
        model_max_length=32768,
        clean_up_tokenization_spaces=False,
        eos_token="<|end|>",
        additional_special_tokens=["<|user|>", "<|assistant|>"],
    )
    if chat:
        tokens["chat_template"] = (
            "{% for m in messages %}"
            "{% if (loop.index0 % 2 == 0 and m['role'] != 'user') or "
            "(loop.index0 % 2 == 1 and m['role'] != 'assistant') %}"
            "{{ raise_exception('Alternate user and assistant turns, starting with user.') }}"
            "{% endif %}"
            "{% if '<|user|>' in m['content'] or '<|assistant|>' in m['content'] or "
            "'<|end|>' in m['content'] %}{{ raise_exception('Reserved marker.') }}{% endif %}"
            "{% if m['role']=='user' %}{{ '<|user|>' + m['content'] }}"
            "{% else %}{{ '<|assistant|>' + m['content'] + '<|end|>' }}{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{% if messages|length % 2 == 0 %}{{ raise_exception('Expected a user prompt.') }}{% endif %}"
            "{{ '<|assistant|>' }}{% endif %}"
        )
    return {"config.json": text(structure), "tokenizer_config.json": text(tokens)}


def tensors(state, c):
    src = dict(state)
    dst = {
        "model.embed_tokens.weight": src.pop("emb.weight"),
        "model.norm.weight": src.pop("norm.weight"),
    }
    dim = c["d"]
    kv = dim // c["heads"] * c["kv"]
    for i in range(c["layers"]):
        key = f"blocks.{i}."
        target = f"model.layers.{i}."
        for t in ("weight", "bias"):
            proj = src.pop(key + "qkv." + t).split([dim, kv, kv], dim=0)
            for name, p in zip(("q", "k", "v"), proj, strict=True):
                dst[target + "self_attn." + name + "_proj." + t] = p
        dst[target + "input_layernorm.weight"] = src.pop(key + "in_norm.weight")
        dst[target + "post_attention_layernorm.weight"] = src.pop(
            key + "post_norm.weight"
        )
        dst[target + "self_attn.o_proj.weight"] = src.pop(key + "proj.weight")
        gate, up = src.pop(key + "ff.weight").chunk(2, dim=0)
        dst[target + "mlp.gate_proj.weight"] = gate
        dst[target + "mlp.up_proj.weight"] = up
        dst[target + "mlp.down_proj.weight"] = src.pop(key + "down.weight")
    if src:
        raise ValueError("Unmapped tensors")
    assert len(dst) == 12 * c["layers"] + 2
    assert sum(w.numel() for w in state.values()) == sum(
        w.numel() for w in dst.values()
    )
    return dst


def fused(weights, c):
    src = dict(weights)
    dst = {
        "emb.weight": src.pop("model.embed_tokens.weight"),
        "norm.weight": src.pop("model.norm.weight"),
    }
    for i in range(c["layers"]):
        key = f"blocks.{i}."
        target = f"model.layers.{i}."
        for t in ("weight", "bias"):
            dst[key + "qkv." + t] = torch.cat(
                [
                    src.pop(target + "self_attn." + p + "_proj." + t)
                    for p in ("q", "k", "v")
                ]
            )
        dst[key + "in_norm.weight"] = src.pop(target + "input_layernorm.weight")
        dst[key + "post_norm.weight"] = src.pop(
            target + "post_attention_layernorm.weight"
        )
        dst[key + "proj.weight"] = src.pop(target + "self_attn.o_proj.weight")
        dst[key + "ff.weight"] = torch.cat(
            [
                src.pop(target + "mlp." + name + "_proj.weight")
                for name in ("gate", "up")
            ]
        )
        dst[key + "down.weight"] = src.pop(target + "mlp.down_proj.weight")
    if src:
        raise ValueError("Unexpected tensors")
    return dst
