# encoding: utf-8
"""
CLIP ViT-B/16 Backbone with PRIDE Domain-Generalization Modules:
  1. Shallow Patch-MixStyle (after Stage-1 block 2 & Stage-2 block 5):
     Cross-domain spatial instance-style mixing on patch tokens (training only).
  2. Deep 3-Block Residual Token-DIDN (entering Stage-4 blocks 9, 10, 11):
     Selective instance-statistics recovery + progressive DANN GRL domain adversarial
     disentanglement on 2D spatial patch tokens, with zero-shock residual blending
     to preserve OpenAI CLIP 400M pretrained feature geometry from iteration 0.
  3. Config switchable: setting use_mixstyle=False, in_layer4_mode='none'
     degenerates bit-for-bit to pure CLIP ViT-B/16 baseline for clean ablation.
"""

import math
import random
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.didn import DIDN


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class PatchMixStyle(nn.Module):
    """Cross-domain MixStyle on ViT 2D spatial patch tokens (training-time only)."""

    def __init__(self, p=0.5, alpha=0.3, eps=1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps
        self._beta = torch.distributions.Beta(alpha, alpha)

    def forward(self, x_seq, gh, gw):
        # x_seq: [1 + N, B, C]
        if (not self.training) or (random.random() > self.p):
            return x_seq
        L, B, C = x_seq.shape
        if B < 2:
            return x_seq

        input_dtype = x_seq.dtype
        cls_tok = x_seq[:1]   # [1, B, C]
        patch_tok = x_seq[1:] # [N, B, C]

        with torch.cuda.amp.autocast(enabled=False):
            fmap = patch_tok.permute(1, 2, 0).contiguous().view(B, C, gh, gw).float()
            mu = fmap.mean(dim=[2, 3], keepdim=True)
            var = fmap.var(dim=[2, 3], unbiased=False, keepdim=True)
            sig = (var + self.eps).sqrt()
            x_normed = (fmap - mu) / sig

            perm = torch.randperm(B, device=fmap.device)
            mu2, sig2 = mu[perm], sig[perm]

            lmda = self._beta.sample((B, 1, 1, 1)).to(device=fmap.device, dtype=torch.float32)
            mu_mix = mu * lmda + mu2 * (1.0 - lmda)
            sig_mix = sig * lmda + sig2 * (1.0 - lmda)
            fmap_out = x_normed * sig_mix + mu_mix

        patch_out = fmap_out.view(B, C, gh * gw).permute(2, 0, 1).contiguous().to(input_dtype)
        return torch.cat([cls_tok, patch_out], dim=0)


class TokenDIDN(DIDN):
    """Spatial Patch-Token DIDN for Vision Transformer (PRIDE on ViT).

    Subclasses DIDN so trainer.py's `isinstance(m, DIDN)` hooks (warmup freeze
    exemption, separate gradient clipping, progressive DANN GRL alpha schedule,
    and adversarial loss collection) work seamlessly.
    """

    def __init__(self, num_features=768, num_domains=3, gate_hidden=128, eps=1e-5, init_blend=0.20):
        super().__init__(
            num_features=num_features,
            num_domains=num_domains,
            gate_hidden=gate_hidden,
            eps=eps,
        )
        init_logit = math.log(init_blend / (1.0 - init_blend))
        self.mix_logit = nn.Parameter(torch.full((1, num_features, 1, 1), init_logit))

    def forward_tokens(self, x_seq, gh, gw):
        # x_seq: [1 + N, B, C]
        L, B, C = x_seq.shape
        input_dtype = x_seq.dtype
        cls_tok = x_seq[:1]    # [1, B, C]
        patch_tok = x_seq[1:]  # [N, B, C]

        with torch.cuda.amp.autocast(enabled=False):
            x = patch_tok.permute(1, 2, 0).contiguous().view(B, C, gh, gw).float()

            mu = x.mean(dim=[2, 3])                           # [B, C]
            var = x.var(dim=[2, 3], unbiased=False)           # [B, C]
            sigma = (var + self.eps).sqrt()                   # [B, C]

            x_normed = (x - mu.view(B, C, 1, 1)) / sigma.view(B, C, 1, 1)

            s = F.layer_norm(torch.cat([mu, sigma], dim=1), (2 * C,))  # [B, 2C] zero-mean unit-var -> prevents gate saturation
            g = self.gate_net(s)                              # [B, 2C] in [0, 1]
            g_mu, g_sigma = g[:, :C], g[:, C:]

            scale = (
                self.weight.view(1, C, 1, 1)
                + g_sigma.view(B, C, 1, 1) * sigma.view(B, C, 1, 1)
            ).clamp(-50.0, 50.0)
            shift = (
                self.bias.view(1, C, 1, 1)
                + g_mu.view(B, C, 1, 1) * mu.view(B, C, 1, 1)
            ).clamp(-50.0, 50.0)

            x_didn = x_normed * scale + shift

            # Learnable per-channel residual blend (starts at 0.20 to prevent step-0 CLIP feature shock)
            rho = torch.sigmoid(self.mix_logit.float())       # [1, C, 1, 1]
            x_out = (1.0 - rho) * x + rho * x_didn

            if self.training:
                x_mean = x_out.mean(dim=[2, 3])
                x_std = (x_out.var(dim=[2, 3], unbiased=False) + self.eps).sqrt()
                # Scale-invariant unit-sphere normalization: J_norm(u)*u == 0 -> GRL cannot explode ViT residual norm!
                x_pooled = torch.cat([
                    F.normalize(x_mean, p=2, dim=1),
                    F.normalize(x_std, p=2, dim=1),
                ], dim=1)                                     # [B, 2C], ||x_pooled||_2 == sqrt(2)
                domain_logits = self.domain_clf(self.grl(x_pooled))
                self._aux = {
                    'domain_logits': domain_logits,
                    'gate': g.detach(),
                    'rho': float(rho.detach().mean().item()),
                }
            else:
                self._aux = None

        patch_out = x_out.view(B, C, gh * gw).permute(2, 0, 1).contiguous().to(input_dtype)
        return torch.cat([cls_tok, patch_out], dim=0)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, x):
        # x: [seq_len, batch, d_model]
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class VisionTransformerPRIDE(nn.Module):
    """CLIP ViT-B/16 Visual Encoder equipped with PRIDE (Patch-MixStyle + 3-Block Token-DIDN)."""

    def __init__(
        self,
        input_resolution=224,
        patch_size=16,
        stride_size=16,
        width=768,
        layers=12,
        heads=12,
        use_mixstyle=True,
        in_layer4_mode='didn',
        num_domains=3,
        gate_hidden=128,
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.stride_size = stride_size
        self.width = width
        self.layers = layers
        self.use_mixstyle = bool(use_mixstyle)
        self.in_layer4_mode = in_layer4_mode

        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=stride_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        num_patches = (input_resolution // patch_size) ** 2
        self.positional_embedding = nn.Parameter(scale * torch.randn(num_patches + 1, width))
        self.ln_pre = nn.LayerNorm(width, eps=1e-5)

        self.transformer = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width, eps=1e-5)

        # Stage-1 (after block 2) & Stage-2 (after block 5) Patch-MixStyle
        if self.use_mixstyle:
            self.mixstyle1 = PatchMixStyle(p=0.5, alpha=0.3)
            self.mixstyle2 = PatchMixStyle(p=0.5, alpha=0.3)
        else:
            self.mixstyle1 = None
            self.mixstyle2 = None

        # Stage-4 (entering blocks 9, 10, 11) 3-block spatial Token-DIDN
        self.deep_block_indices = (9, 10, 11)
        if self.in_layer4_mode == 'didn':
            self.token_didns = nn.ModuleDict({
                str(b_idx): TokenDIDN(
                    num_features=width,
                    num_domains=num_domains,
                    gate_hidden=gate_hidden,
                )
                for b_idx in self.deep_block_indices
            })
        else:
            self.token_didns = None

    @property
    def output_dim(self):
        return self.width

    def _interpolate_pos(self, gh, gw, dtype):
        pos = self.positional_embedding.float()
        N = gh * gw
        orig_N = pos.shape[0] - 1
        if N == orig_N and gh == gw:
            return pos.unsqueeze(0).to(dtype)

        cls_pos = pos[:1]      # [1, width]
        patch_pos = pos[1:]    # [orig_N, width]
        orig_side = int(math.sqrt(orig_N))
        patch_pos = patch_pos.reshape(1, orig_side, orig_side, self.width).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos, size=(gh, gw), mode='bicubic', align_corners=False
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, N, self.width)
        return torch.cat([cls_pos.unsqueeze(0), patch_pos], dim=1).to(dtype)

    def forward(self, x):
        B = x.shape[0]

        x = self.conv1(x)                                      # [B, width, gh, gw]
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(B, self.width, -1).permute(0, 2, 1)      # [B, N, width]

        cls = self.class_embedding.to(x.dtype).unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)                         # [B, 1+N, width]
        x = x + self._interpolate_pos(gh, gw, x.dtype)
        x = self.ln_pre(x)

        # [1+N, B, width]
        x = x.permute(1, 0, 2)

        for idx, block in enumerate(self.transformer):
            if self.token_didns is not None and str(idx) in self.token_didns:
                x = self.token_didns[str(idx)].forward_tokens(x, gh, gw)

            x = block(x)

            if self.use_mixstyle:
                if idx == 2 and self.mixstyle1 is not None:
                    x = self.mixstyle1(x, gh, gw)
                elif idx == 5 and self.mixstyle2 is not None:
                    x = self.mixstyle2(x, gh, gw)

        cls_out = x[0, :, :]                                   # [B, width]
        return self.ln_post(cls_out)


def _convert_hf_clip_vision_state_dict(state_dict):
    """Convert HuggingFace `openai/clip-vit-base-patch16` state_dict to OpenAI CLIP ViT keys."""
    visual_sd = {}
    visual_sd['conv1.weight'] = state_dict['vision_model.embeddings.patch_embedding.weight'].float()
    visual_sd['class_embedding'] = state_dict['vision_model.embeddings.class_embedding'].float()
    visual_sd['positional_embedding'] = state_dict['vision_model.embeddings.position_embedding.weight'].float()

    pre_ln_prefix = (
        'vision_model.pre_layrnorm'
        if 'vision_model.pre_layrnorm.weight' in state_dict
        else 'vision_model.pre_layernorm'
    )
    visual_sd['ln_pre.weight'] = state_dict[f'{pre_ln_prefix}.weight'].float()
    visual_sd['ln_pre.bias'] = state_dict[f'{pre_ln_prefix}.bias'].float()

    visual_sd['ln_post.weight'] = state_dict['vision_model.post_layernorm.weight'].float()
    visual_sd['ln_post.bias'] = state_dict['vision_model.post_layernorm.bias'].float()

    num_layers = 0
    while f'vision_model.encoder.layers.{num_layers}.self_attn.q_proj.weight' in state_dict:
        i = num_layers
        p = f'vision_model.encoder.layers.{i}'
        t = f'transformer.{i}'

        qw = state_dict[f'{p}.self_attn.q_proj.weight'].float()
        kw = state_dict[f'{p}.self_attn.k_proj.weight'].float()
        vw = state_dict[f'{p}.self_attn.v_proj.weight'].float()
        qb = state_dict[f'{p}.self_attn.q_proj.bias'].float()
        kb = state_dict[f'{p}.self_attn.k_proj.bias'].float()
        vb = state_dict[f'{p}.self_attn.v_proj.bias'].float()

        visual_sd[f'{t}.attn.in_proj_weight'] = torch.cat([qw, kw, vw], dim=0)
        visual_sd[f'{t}.attn.in_proj_bias'] = torch.cat([qb, kb, vb], dim=0)
        visual_sd[f'{t}.attn.out_proj.weight'] = state_dict[f'{p}.self_attn.out_proj.weight'].float()
        visual_sd[f'{t}.attn.out_proj.bias'] = state_dict[f'{p}.self_attn.out_proj.bias'].float()

        visual_sd[f'{t}.ln_1.weight'] = state_dict[f'{p}.layer_norm1.weight'].float()
        visual_sd[f'{t}.ln_1.bias'] = state_dict[f'{p}.layer_norm1.bias'].float()

        visual_sd[f'{t}.mlp.c_fc.weight'] = state_dict[f'{p}.mlp.fc1.weight'].float()
        visual_sd[f'{t}.mlp.c_fc.bias'] = state_dict[f'{p}.mlp.fc1.bias'].float()
        visual_sd[f'{t}.mlp.c_proj.weight'] = state_dict[f'{p}.mlp.fc2.weight'].float()
        visual_sd[f'{t}.mlp.c_proj.bias'] = state_dict[f'{p}.mlp.fc2.bias'].float()

        visual_sd[f'{t}.ln_2.weight'] = state_dict[f'{p}.layer_norm2.weight'].float()
        visual_sd[f'{t}.ln_2.bias'] = state_dict[f'{p}.layer_norm2.bias'].float()
        num_layers += 1

    return visual_sd


def load_clip_vit_weights(model, path):
    """Load CLIP ViT-B/16 weights from either OpenAI JIT (.pt) or HuggingFace (.bin) checkpoint."""
    print(f"[ViT-PRIDE] Loading CLIP ViT-B/16 weights from {path} ...")
    try:
        jit_model = torch.jit.load(path, map_location='cpu')
        state_dict = jit_model.state_dict()
    except Exception:
        state_dict = torch.load(path, map_location='cpu')
        if isinstance(state_dict, dict) and 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']

    if any(k.startswith('vision_model.') for k in state_dict.keys()):
        visual_sd = _convert_hf_clip_vision_state_dict(state_dict)
        fmt = "HuggingFace openai/clip-vit-base-patch16"
    elif any(k.startswith('visual.') for k in state_dict.keys()):
        visual_sd = {}
        for k, v in state_dict.items():
            if not k.startswith('visual.'):
                continue
            new_k = k[len('visual.'):]
            if new_k == 'proj':
                continue
            new_k = new_k.replace('transformer.resblocks.', 'transformer.')
            visual_sd[new_k] = v.float()
        fmt = "OpenAI CLIP JIT"
    else:
        visual_sd = {k: v.float() for k, v in state_dict.items()}
        fmt = "Direct ViT state_dict"

    expected_pretrained_keys = [
        k for k in model.state_dict().keys()
        if not k.startswith('token_didns.') and not k.startswith('mixstyle')
    ]
    missing_pretrained = [k for k in expected_pretrained_keys if k not in visual_sd]
    assert len(missing_pretrained) == 0, (
        f"Missing pretrained CLIP ViT keys ({len(missing_pretrained)}): {missing_pretrained[:10]}"
    )

    msg = model.load_state_dict(visual_sd, strict=False)
    unexpected = [k for k in msg.unexpected_keys]
    assert len(unexpected) == 0, f"Unexpected keys when loading CLIP ViT: {unexpected[:10]}"
    print(f"[ViT-PRIDE] Successfully loaded {len(visual_sd)} pretrained CLIP tensors ({fmt})!")


def build_vit_pride(
    pretrain_path=None,
    stride_size=16,
    use_mixstyle=True,
    in_layer4_mode='didn',
    num_domains=3,
    gate_hidden=128,
):
    model = VisionTransformerPRIDE(
        input_resolution=224,
        patch_size=16,
        stride_size=stride_size,
        width=768,
        layers=12,
        heads=12,
        use_mixstyle=use_mixstyle,
        in_layer4_mode=in_layer4_mode,
        num_domains=num_domains,
        gate_hidden=gate_hidden,
    )
    if pretrain_path:
        load_clip_vit_weights(model, pretrain_path)
    return model
