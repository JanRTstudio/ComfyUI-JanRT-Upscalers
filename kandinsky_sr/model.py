"""Kandinsky ImageSR 2.0 transformer on ComfyUI's own Kandinsky 5 layers.

The layers (patch embedding, modulation, self-attention, feed-forward, output layer) are the classes in
ComfyUI core `comfy/ldm/kandinsky5/model.py`, built with `comfy.ops` so ComfyUI can cast, offload and fp8 them.
What ImageSR changes, after the official release (https://github.com/kandinskylab/kandinsky-image-sr, MIT,
`baked_transformer.py`):
  * no text tower: the zero-text cross-attention of each block is a baked per-timestep bias (`xattn_bias_table`),
    and the time embedding is a baked table (`time_embed_table`), one row per supported timestep;
  * norms, modulation and residual sums run in fp32, RoPE in fp32 then bf16, as in the release;
  * RoPE positions are 0..n-1 on every axis (scale factor 1), not core Kandinsky 5's (1, 2, 2).
State-dict keys are the official Diffusers keys, so the official shards load as they are.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from comfy.ldm.kandinsky5.model import FeedForward, Modulation, OutLayer, SelfAttention, VisualEmbeddings
from comfy.ldm.modules.attention import optimized_attention


def layer_norm_f32(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


def rope_3d(axes_dims, grid, device, max_period=10000.0):
    """Rotation matrices per token, as Diffusers' Kandinsky5RoPE3D with positions arange(n) and scale 1.
    returns: 1, S, 1, D/2, 2, 2 (fp32)"""
    parts = []
    for axis_dim, n in zip(axes_dims, grid):
        half = axis_dim // 2
        freq = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
        parts.append(torch.outer(torch.arange(n, dtype=torch.float32), freq))
    t, h, w = grid
    args = torch.cat([
        parts[0].view(1, t, 1, 1, -1).expand(1, t, h, w, -1),
        parts[1].view(1, 1, h, 1, -1).expand(1, t, h, w, -1),
        parts[2].view(1, 1, 1, w, -1).expand(1, t, h, w, -1),
    ], dim=-1).to(device)
    cos, sin = torch.cos(args), torch.sin(args)
    rope = torch.stack([cos, -sin, sin, cos], dim=-1).view(*args.shape, 2, 2)
    return rope.unsqueeze(-4).flatten(1, 3)


def apply_rope(x, rope):
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope * x_).sum(dim=-1).reshape(*x.shape).to(torch.bfloat16).type_as(x)


def self_attention(attn: SelfAttention, x, rope):
    """Core SelfAttention's weights, the release's precision: q/k norm in fp32, RoPE in fp32."""
    b, s, _ = x.shape
    q = attn.to_query(x).view(b, s, attn.num_heads, -1)
    k = attn.to_key(x).view(b, s, attn.num_heads, -1)
    v = attn.to_value(x).view(b, s, attn.num_heads, -1)
    q = apply_rope(attn.query_norm(q.float()).type_as(q), rope)
    k = apply_rope(attn.key_norm(k.float()).type_as(k), rope)
    out = optimized_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn.num_heads, skip_reshape=True)
    return attn.out_layer(out)


class BakedBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, num_timesteps, settings):
        super().__init__()
        self.visual_modulation = Modulation(time_dim, model_dim, 9, operation_settings=settings)
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=settings)
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=settings)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32, device=settings["device"]))

    def forward(self, x, time_embed, rope, t_index):
        attn, _cross, ff = torch.chunk(self.visual_modulation(time_embed).unsqueeze(1), 3, dim=-1)
        shift, scale, gate = torch.chunk(attn, 3, dim=-1)
        out = (layer_norm_f32(x) * (scale.float() + 1.0) + shift.float()).type_as(x)
        x = (x.float() + gate.float() * self_attention(self.self_attention, out, rope).float()).type_as(x)
        # the zero-text cross-attention, baked: one bias row per timestep
        x = (x.float() + self.xattn_bias_table.to(x.device).index_select(0, t_index).unsqueeze(1)).type_as(x)
        shift, scale, gate = torch.chunk(ff, 3, dim=-1)
        out = (layer_norm_f32(x) * (scale.float() + 1.0) + shift.float()).type_as(x)
        return (x.float() + gate.float() * self.feed_forward(out).float()).type_as(x)


class KandinskyImageSR(nn.Module):
    def __init__(self, config, operations, device=None, dtype=None):
        super().__init__()
        if config.get("visual_cond", False) or config.get("attention_type", "regular") != "regular":
            raise ValueError("only the released configuration (visual_cond false, regular attention) is supported")
        settings = {"operations": operations, "device": device, "dtype": dtype}
        model_dim, time_dim, ff_dim = config["model_dim"], config["time_dim"], config["ff_dim"]
        self.patch_size = tuple(config["patch_size"])
        self.axes_dims = tuple(config["axes_dims"])
        self.baked_timesteps = tuple(float(t) for t in config["baked_timesteps"])
        self.baked_latent_size = int(config["baked_latent_size"])
        n_t = len(self.baked_timesteps)
        self.visual_embeddings = VisualEmbeddings(math.prod(self.patch_size) * config["in_visual_dim"], model_dim, self.patch_size, operation_settings=settings)
        self.visual_transformer_blocks = nn.ModuleList(
            BakedBlock(model_dim, time_dim, ff_dim, sum(self.axes_dims), n_t, settings) for _ in range(config["num_visual_blocks"]))
        self.out_layer = OutLayer(model_dim, time_dim, config["out_visual_dim"], self.patch_size, operation_settings=settings)
        self.register_buffer("time_embed_table", torch.zeros(n_t, time_dim, dtype=torch.float32, device=device))

    def timestep_index(self, t):
        for i, value in enumerate(self.baked_timesteps):
            if abs(value - t) <= 1e-6:
                return i
        raise ValueError(f"t={t} is not baked into this model; available: {list(self.baked_timesteps)}")

    def forward(self, latents, t_index):
        """latents: B C H W (FLUX.1 VAE latents x scaling factor), one 128x128 tile each.
        returns: the flow velocity v, B C H W fp32. The caller steps once: corrected = latents - t * v."""
        if tuple(latents.shape[-2:]) != (self.baked_latent_size,) * 2:
            raise ValueError(f"expected {self.baked_latent_size}x{self.baked_latent_size} latent tiles, got {tuple(latents.shape[-2:])}")
        time_embed = self.time_embed_table.to(latents.device).index_select(0, t_index)
        x = self.visual_embeddings(latents.unsqueeze(2))          # B C 1 H W -> B 1 h w D
        grid = x.shape[1:4]
        rope = rope_3d(self.axes_dims, grid, x.device)
        x = x.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            x = block(x, time_embed, rope, t_index)
        x = x.reshape(x.shape[0], *grid, -1)
        shift, scale = torch.chunk(self.out_layer.modulation(time_embed), 2, dim=-1)
        x = (layer_norm_f32(x) * (scale.float()[:, None, None, None] + 1.0) + shift.float()[:, None, None, None]).type_as(x)
        x = self.out_layer.out_layer(x)
        b, t, h, w, _ = x.shape
        pt, ph, pw = self.patch_size
        x = x.view(b, t, h, w, -1, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(2, 3).flatten(3, 4).flatten(4, 5)
        return x.squeeze(2).float()
