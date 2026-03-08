"""
Vision Transformer (ViT) backbone for ReID.
Implements CLIP ViT-B/16 architecture with:
- Arbitrary input sizes via positional embedding interpolation (e.g., 256×128)
- Extra tokens support (for domain prompts in Phase 1)
- CLIP pretrained weight loading
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [seq_len, batch, d_model]
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class VisionTransformer(nn.Module):
    """CLIP ViT Visual Encoder adapted for ReID.

    Output: [CLS] token features (768-dim for ViT-B, no CLIP projection).
    Supports non-square inputs (e.g., 256×128 for ReID) via pos-embed interpolation.
    """

    def __init__(self, input_resolution=224, patch_size=16, width=768,
                 layers=12, heads=12):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.width = width
        self.layers = layers

        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size,
                               stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        num_patches = (input_resolution // patch_size) ** 2
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(num_patches + 1, width)
        )
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Sequential(
            *[ResidualAttentionBlock(width, heads) for _ in range(layers)]
        )
        self.ln_post = nn.LayerNorm(width)

    @property
    def output_dim(self):
        return self.width

    def forward(self, x, extra_tokens=None):
        """
        Args:
            x: [B, 3, H, W] images
            extra_tokens: [B, M, width] optional tokens inserted after CLS
                          (for domain prompts in Phase 1)
        Returns:
            [B, width] CLS token features
        """
        B = x.shape[0]

        # Patch embedding
        x = self.conv1(x)                                    # [B, width, gh, gw]
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(B, self.width, -1).permute(0, 2, 1)    # [B, N, width]

        # Prepend CLS token
        cls = self.class_embedding.to(x.dtype) + torch.zeros(
            B, 1, self.width, dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1)                        # [B, 1+N, width]

        # Positional embeddings (interpolated for non-square inputs)
        x = x + self._interpolate_pos(gh, gw, x.dtype, x.device)

        # Insert extra tokens between CLS and patches
        if extra_tokens is not None:
            x = torch.cat([x[:, :1], extra_tokens, x[:, 1:]], dim=1)

        x = self.ln_pre(x)

        # Transformer expects [seq_len, batch, dim]
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)

        # CLS token → LayerNorm
        return self.ln_post(x[:, 0, :])                       # [B, width]

    def _interpolate_pos(self, gh, gw, dtype, device):
        """Interpolate positional embeddings for arbitrary grid sizes.

        CLIP trains on 224×224 → 14×14 grid. ReID uses 256×128 → 16×8 grid.
        Bicubic interpolation adapts the learned 14×14 positional embeddings to 16×8.
        """
        pos = self.positional_embedding.to(dtype)
        N = gh * gw
        orig_N = pos.shape[0] - 1

        if N == orig_N:
            return pos.unsqueeze(0)

        cls_pos = pos[:1]                                      # [1, width]
        patch_pos = pos[1:]                                    # [orig_N, width]

        orig_side = int(math.sqrt(orig_N))
        patch_pos = patch_pos.reshape(1, orig_side, orig_side, self.width)
        patch_pos = patch_pos.permute(0, 3, 1, 2)             # [1, width, s, s]
        patch_pos = F.interpolate(
            patch_pos.float(), size=(gh, gw),
            mode='bicubic', align_corners=False
        ).to(dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, N, self.width)

        return torch.cat([cls_pos.unsqueeze(0), patch_pos], dim=1)


def build_vit(pretrain_path=None):
    """Build ViT-B/16 and optionally load CLIP pretrained weights."""
    model = VisionTransformer(
        input_resolution=224, patch_size=16,
        width=768, layers=12, heads=12
    )
    if pretrain_path and pretrain_path != '':
        _load_clip_weights(model, pretrain_path)
    return model


def _load_clip_weights(model, path):
    """Load CLIP ViT-B/16 checkpoint (JIT format) into VisionTransformer."""
    print(f"Loading CLIP ViT weights from {path}")

    try:
        jit_model = torch.jit.load(path, map_location='cpu')
        state_dict = jit_model.state_dict()
    except RuntimeError:
        state_dict = torch.load(path, map_location='cpu')
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']

    # Extract visual encoder keys, strip 'visual.' prefix
    visual_sd = {}
    for k, v in state_dict.items():
        if not k.startswith('visual.'):
            continue
        new_k = k[len('visual.'):]
        if new_k == 'proj':
            continue                # skip CLIP text-matching projection
        # Rename: transformer.resblocks.X → transformer.X
        new_k = new_k.replace('transformer.resblocks.', 'transformer.')
        visual_sd[new_k] = v.float()  # fp16 → fp32

    msg = model.load_state_dict(visual_sd, strict=False)
    if msg.missing_keys:
        print(f"  missing keys: {msg.missing_keys}")
    if msg.unexpected_keys:
        print(f"  unexpected keys: {msg.unexpected_keys}")
    print(f"  Loaded {len(visual_sd)} weight tensors from CLIP")
