"""Kandinsky ImageSR 2.0 Flash (2B) on ComfyUI's own Kandinsky 5 layers.

Adapted from the Kandinsky Lab's ComfyUI pull request #18580 (head ade3371b6, GPL-3.0 as ComfyUI): neighborhood attention,
a width per block and the bridge between block 34 and 35. Left out: the pull request's memory-compiler scopes, which stop
on Windows with "aimdo memory compile error" (comfy-aimdo 0.6.2)."""
import torch
from torch import nn

import comfy.ldm.kandinsky5.model as k5
import comfy.ops
import comfy.quant_ops
from comfy.ldm.flux.math import apply_rope1

BRIDGE_BLOCK = 35  # the bridge layer runs before this block
WINDOW = 31        # each token sees a 31x31 neighborhood


class NeighborhoodAttention(nn.Module):
    def __init__(self, model_dim, inner_dim, head_dim, operations, device, dtype):
        super().__init__()
        self.head_dim = head_dim
        self.qkv = operations.Linear(model_dim, 3 * inner_dim, device=device, dtype=dtype)
        self.query_norm = operations.RMSNorm(head_dim, device=device, dtype=dtype)
        self.key_norm = operations.RMSNorm(head_dim, device=device, dtype=dtype)
        self.out_layer = operations.Linear(inner_dim, model_dim, device=device, dtype=dtype)

    def forward(self, x, freqs, height, width):
        q, k, v = self.qkv(x).view(*x.shape[:2], 3, -1, self.head_dim).unbind(2)
        q = apply_rope1(self.query_norm(q), freqs).type_as(v)
        k = apply_rope1(self.key_norm(k), freqs).type_as(v)
        window = min(WINDOW, height, width)
        window -= window % 2 == 0  # odd windows only
        shape = (-1, height, width, v.shape[-2], self.head_dim)
        out = comfy.quant_ops.ck.na2d(q.reshape(shape), k.reshape(shape), v.reshape(shape), window)
        return self.out_layer(out.reshape(*x.shape[:2], -1))


class FlashBlock(nn.Module):
    def __init__(self, model_dim, inner_dim, ff_dim, head_dim, num_baked, operations, device, dtype):
        super().__init__()
        self.visual_modulation_table = nn.Parameter(torch.empty(num_baked, 6 * model_dim, device=device, dtype=dtype))
        self.xattn_bias_table = nn.Parameter(torch.empty(num_baked, model_dim, device=device, dtype=dtype))
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.self_attention = NeighborhoodAttention(model_dim, inner_dim, head_dim, operations, device, dtype)
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.feed_forward = k5.FeedForward(model_dim, ff_dim, operation_settings={"operations": operations, "device": device, "dtype": dtype})

    def forward(self, x, time_weights, freqs, height, width, compute_dtype):
        params = (time_weights @ comfy.ops.cast_to_input(self.visual_modulation_table, time_weights)).to(x.dtype).chunk(2, dim=-1)
        shift, scale, gate = k5.get_shift_scale_gate(params[0])
        out = k5.apply_scale_shift_norm(self.self_attention_norm, x, scale, shift).to(compute_dtype)
        x = k5.apply_gate_sum(x, self.self_attention(out, freqs, height, width), gate)
        x = x + (time_weights @ comfy.ops.cast_to_input(self.xattn_bias_table, time_weights)).to(x.dtype).unsqueeze(1)
        shift, scale, gate = k5.get_shift_scale_gate(params[1])
        out = k5.apply_scale_shift_norm(self.feed_forward_norm, x, scale, shift).to(compute_dtype)
        return k5.apply_gate_sum(x, self.feed_forward(out), gate)


class KandinskyFlash(k5.Kandinsky5):
    def __init__(self, flash_layout=(), dtype=None, device=None, operations=None, **kwargs):
        super().__init__(num_visual_blocks=0, dtype=dtype, device=device, operations=operations, **kwargs)
        head_dim = sum(kwargs["axes_dims"])
        self.bridge = operations.Linear(self.model_dim, self.model_dim, bias=False, device=device, dtype=dtype)
        self.bridge_bias = nn.Parameter(torch.empty(self.model_dim, device=device, dtype=dtype))
        self.visual_transformer_blocks = nn.ModuleList(
            FlashBlock(self.model_dim, inner, ff, head_dim, len(self.baked_timesteps), operations, device, dtype) for inner, ff in flash_layout)

    def forward_orig(self, x, timestep, context, y, freqs, freqs_text, transformer_options={}, **kwargs):
        weights = self.baked_timestep_weights(timestep)
        time_embed = (weights @ comfy.ops.cast_to_input(self.time_embed_table, weights)).to(x.dtype)
        embed = self.visual_embeddings(x)
        shape = embed.shape[:-1]
        height, width = shape[-2:]
        embed = embed.flatten(1, -2).float()  # residuals add up in fp32, the layers run in the model's dtype
        for i, block in enumerate(self.visual_transformer_blocks):
            if i == BRIDGE_BLOCK:
                embed = embed + self.bridge(embed.to(x.dtype)) + comfy.ops.cast_to_input(self.bridge_bias, embed)
            embed = block(embed, weights, freqs, height, width, x.dtype)
        return self.out_layer(embed.to(x.dtype).reshape(*shape, -1), time_embed)
