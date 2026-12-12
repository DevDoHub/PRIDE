# encoding: utf-8
"""
CLIP-PRIDE: Two-Stage Image-Text Anchored Domain-Generalizable Re-ID with
  1. Domain-Debiased CLIP Text Prompt Anchoring (Stage 1: frozen Vision & Text Encoders,
     learns 13,742 ID text anchors "A photo of a [X1][X2][X3][X4] person." purified via GRL).
  2. True No-Bypass Spatial-DIDN in Deep ViT Stage-4 (Blocks 9, 10, 11) + CLS GRL Adversary:
     Exact DIDN formula x_out = IN(x) * (gamma + g_sigma * sigma) + (beta + g_mu * mu)
     with ZERO residual bypass highway so 100% of deep spatial features are regulated by DIDN,
     paired with scale-invariant spherical GRL domain discriminators.
  3. Shallow Cross-Domain Patch-MixStyle (after Stage-1 Block 2 & Stage-2 Block 5).
  4. Dual-View Strong Style Augmentation + Dual JS Consistency (Stage 2 trainer):
     Simultaneously aligns clean & strong-augmented views on BOTH the 13,742 Frozen CLIP
     Text-Anchor semantic distribution P_i2t and the visual ID classifier distribution P_cls.
  5. Multi-level Euclidean SoftMargin Triplets (Block-11 768d, Block-12 768d, CLIP-Proj 512d)
     and 1280-d ([768d, 512d]) inference representation.
"""

import math
import random
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clip_tokenizer import tokenize
from .didn import DIDN, GradientReversal, dann_alpha_schedule


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class PatchMixStyle(nn.Module):
    """Shallow cross-domain instance-style mixing on 2D ViT patch tokens (training only)."""

    def __init__(self, p=0.5, alpha=0.3, eps=1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps
        self._beta = torch.distributions.Beta(alpha, alpha)

    def forward(self, x_seq, gh, gw):
        if (not self.training) or (random.random() > self.p):
            return x_seq
        L, B, C = x_seq.shape
        if B < 2:
            return x_seq
        input_dtype = x_seq.dtype
        cls_tok = x_seq[:1]
        patch_tok = x_seq[1:]

        with torch.cuda.amp.autocast(enabled=False):
            fmap = patch_tok.permute(1, 2, 0).contiguous().view(B, C, gh, gw).float()
            mu = fmap.mean(dim=[2, 3], keepdim=True)
            var = fmap.var(dim=[2, 3], unbiased=False, keepdim=True)
            sig = (var + self.eps).sqrt()
            x_normed = (fmap - mu) / sig

            perm = torch.randperm(B, device=fmap.device)
            lmda = self._beta.sample((B, 1, 1, 1)).to(device=fmap.device, dtype=torch.float32)
            mu_mix = mu * lmda + mu[perm] * (1.0 - lmda)
            sig_mix = sig * lmda + sig[perm] * (1.0 - lmda)
            fmap_out = x_normed * sig_mix + mu_mix

        patch_out = fmap_out.view(B, C, gh * gw).permute(2, 0, 1).contiguous().to(input_dtype)
        return torch.cat([cls_tok, patch_out], dim=0)


class SpatialDIDN(DIDN):
    """True No-Bypass Spatial-DIDN for Deep Vision Transformer Blocks.

    Uses the exact PRIDE DIDN bottleneck equation WITHOUT any external residual bypass:
        x_out = IN(x) * (gamma + g_sigma * sigma) + (beta + g_mu * mu)

    Smooth manifold-preserving initialization:
        gamma_0 = 0.05, beta_0 = 0.0, gate_bias_0 = +1.7346 (g_0 = sigmoid(1.7346) = 0.85).
        At iter 0, x_out ≈ 0.85 * x + 0.05 * IN(x), preserving CLIP's pretrained attention
        geometry while forcing 100% of spatial statistics through `gate_net`!
    """

    def __init__(self, num_features=768, num_domains=3, gate_hidden=128, eps=1e-5, init_gate=0.85):
        super().__init__(
            num_features=num_features,
            num_domains=num_domains,
            gate_hidden=gate_hidden,
            eps=eps,
        )
        nn.init.constant_(self.weight, 0.05)
        nn.init.constant_(self.bias, 0.0)
        init_bias = math.log(init_gate / (1.0 - init_gate))
        nn.init.normal_(self.gate_net[2].weight, std=0.01)
        nn.init.constant_(self.gate_net[2].bias, init_bias)

    def forward_tokens(self, x_seq, gh, gw, record_aux=True):
        # x_seq: [1 + N, B, C]
        L, B, C = x_seq.shape
        input_dtype = x_seq.dtype
        cls_tok = x_seq[:1]
        patch_tok = x_seq[1:]

        with torch.cuda.amp.autocast(enabled=False):
            x = patch_tok.permute(1, 2, 0).contiguous().view(B, C, gh, gw).float()

            mu = x.mean(dim=[2, 3])
            var = x.var(dim=[2, 3], unbiased=False)
            sigma = (var + self.eps).sqrt()

            x_normed = (x - mu.view(B, C, 1, 1)) / sigma.view(B, C, 1, 1)

            s_norm = F.layer_norm(torch.cat([mu, sigma], dim=1), (2 * C,))
            g = self.gate_net(s_norm)  # [B, 2C] in (0, 1)
            g_mu, g_sigma = g[:, :C], g[:, C:]

            scale = (
                self.weight.view(1, C, 1, 1)
                + g_sigma.view(B, C, 1, 1) * sigma.view(B, C, 1, 1)
            ).clamp(-50.0, 50.0)
            shift = (
                self.bias.view(1, C, 1, 1)
                + g_mu.view(B, C, 1, 1) * mu.view(B, C, 1, 1)
            ).clamp(-50.0, 50.0)

            # 100% genuine DIDN output — NO external bypass!
            x_out = x_normed * scale + shift

            if self.training and record_aux:
                x_mean = x_out.mean(dim=[2, 3])
                x_std = (x_out.var(dim=[2, 3], unbiased=False) + self.eps).sqrt()
                x_pooled = torch.cat([
                    F.normalize(x_mean, p=2, dim=1),
                    F.normalize(x_std, p=2, dim=1),
                ], dim=1)
                domain_logits = self.domain_clf(self.grl(x_pooled))
                self._aux = {
                    "domain_logits": domain_logits,
                    "gate": g.detach(),
                }
            else:
                self._aux = None

        patch_out = x_out.view(B, C, gh * gw).permute(2, 0, 1).contiguous().to(input_dtype)
        return torch.cat([cls_tok, patch_out], dim=0)

    def forward_replace_ln(self, x_seq, gh, gw, cls_ln, record_aux=True):
        """Replaces Transformer LayerNorm directly: applies CLS LN to 1x1 [CLS] token and Spatial-DIDN to all H*W spatial tokens."""
        cls_normed = cls_ln(x_seq[:1])
        didned = self.forward_tokens(x_seq, gh, gw, record_aux=record_aux)
        return torch.cat([cls_normed, didned[1:]], dim=0)


class DIDNLayerNorm(DIDN):
    """Adaptive DIDN-LayerNorm for Transformer Blocks (directly inherits pretrained LayerNorm gamma/beta).

    Three-step unified formulation:
      1. Token-wise LayerNorm standardization across C channels:
             x_bar = (x - mu_tok) / sigma_tok
      2. Spatial DIDN channel-style stripping & input-dependent selective restoration on H*W spatial tokens:
             p_hat = (p_bar - mu_c) / sigma_c
             [g_mu, g_sigma] = sigmoid(MLP(LN([mu_c; sigma_c])))
             p_tilde = p_hat * ((1 - g_sigma) * (1 + delta_gamma) + g_sigma * sigma_c)
                       + ((1 - g_mu) * delta_beta + g_mu * mu_c)
      3. Pretrained CLIP LayerNorm affine projection (using imported ln.weight & ln.bias directly):
             y_cls   = cls_bar * gamma_LN + beta_LN
             y_patch = p_tilde * gamma_LN + beta_LN
    """

    def __init__(self, num_features=768, num_domains=3, gate_hidden=128, eps=1e-5, init_gate=0.85):
        super().__init__(
            num_features=num_features,
            num_domains=num_domains,
            gate_hidden=gate_hidden,
            eps=eps,
        )
        # self.weight -> delta_gamma (0-init), self.bias -> delta_beta (0-init)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
        init_bias = math.log(init_gate / (1.0 - init_gate))
        nn.init.normal_(self.gate_net[2].weight, std=0.01)
        nn.init.constant_(self.gate_net[2].bias, init_bias)

    def forward_didn_ln(self, x_seq, gh, gw, ln_weight, ln_bias, record_aux=True):
        L, B, C = x_seq.shape
        input_dtype = x_seq.dtype

        with torch.cuda.amp.autocast(enabled=False):
            x_f = x_seq.float()
            ln_w = ln_weight.float()
            ln_b = ln_bias.float()

            # 1. Parameter-free token-wise LayerNorm standardization
            x_bar = F.layer_norm(x_f, (C,), weight=None, bias=None, eps=self.eps)  # [1 + N, B, C]
            cls_bar = x_bar[:1]
            patch_bar = x_bar[1:]

            # 2. Spatial DIDN channel disentanglement across N = gh * gw spatial tokens
            p = patch_bar.permute(1, 2, 0).contiguous()  # [B, C, N]
            mu = p.mean(dim=2)                           # [B, C]
            var = p.var(dim=2, unbiased=False)           # [B, C]
            sigma = (var + self.eps).sqrt()              # [B, C]

            p_hat = (p - mu.unsqueeze(-1)) / sigma.unsqueeze(-1)  # [B, C, N]

            s_norm = F.layer_norm(torch.cat([mu, sigma], dim=1), (2 * C,))
            g = self.gate_net(s_norm)  # [B, 2C] in (0, 1)
            g_mu, g_sigma = g[:, :C], g[:, C:]

            eff_scale = (
                (1.0 - g_sigma) * (1.0 + self.weight.unsqueeze(0)) + g_sigma * sigma
            ).clamp(-50.0, 50.0)
            eff_shift = (
                (1.0 - g_mu) * self.bias.unsqueeze(0) + g_mu * mu
            ).clamp(-50.0, 50.0)

            p_tilde = p_hat * eff_scale.unsqueeze(-1) + eff_shift.unsqueeze(-1)  # [B, C, N]

            # 3. Apply imported pretrained CLIP LayerNorm affine parameters (gamma_LN, beta_LN)
            cls_out = cls_bar * ln_w.view(1, 1, C) + ln_b.view(1, 1, C)
            p_out = p_tilde * ln_w.view(1, C, 1) + ln_b.view(1, C, 1)

            if self.training and record_aux:
                x_mean = p_out.mean(dim=2)
                x_std = (p_out.var(dim=2, unbiased=False) + self.eps).sqrt()
                x_pooled = torch.cat([
                    F.normalize(x_mean, p=2, dim=1),
                    F.normalize(x_std, p=2, dim=1),
                ], dim=1)
                domain_logits = self.domain_clf(self.grl(x_pooled))
                self._aux = {
                    "domain_logits": domain_logits,
                    "gate": g.detach(),
                }
            else:
                self._aux = None

        patch_out = p_out.permute(2, 0, 1).contiguous().to(input_dtype)
        return torch.cat([cls_out.to(input_dtype), patch_out], dim=0)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, attn_mask=None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)
        self.attn_mask = attn_mask

    def forward(self, x):
        mask = None
        if self.attn_mask is not None:
            mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=mask)[0]
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_replace_ln(self, x, gh, gw, didn_1, didn_2, record_aux=True):
        mask = None
        if self.attn_mask is not None:
            mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        y = didn_1.forward_replace_ln(x, gh, gw, self.ln_1, record_aux=record_aux)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=mask)[0]
        z = didn_2.forward_replace_ln(x, gh, gw, self.ln_2, record_aux=record_aux)
        x = x + self.mlp(z)
        return x

    def forward_didn_ln(self, x, gh, gw, didn_1, didn_2, record_aux=True):
        mask = None
        if self.attn_mask is not None:
            mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        y = didn_1.forward_didn_ln(x, gh, gw, self.ln_1.weight, self.ln_1.bias, record_aux=record_aux)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=mask)[0]
        z = didn_2.forward_didn_ln(x, gh, gw, self.ln_2.weight, self.ln_2.bias, record_aux=record_aux)
        x = x + self.mlp(z)
        return x


class VisionTransformerCLIPPRIDE(nn.Module):
    """CLIP ViT-B/16 Visual Encoder with Shallow Patch-MixStyle + Deep No-Bypass Spatial-DIDN."""

    def __init__(
        self,
        input_resolution=224,
        patch_size=16,
        stride_size=16,
        width=768,
        layers=12,
        heads=12,
        output_dim=512,
        use_mixstyle=True,
        use_didn=True,
        didn_mode="entry",
        num_domains=3,
        gate_hidden=128,
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.stride_size = stride_size
        self.width = width
        self.output_dim = output_dim
        self.use_mixstyle = bool(use_mixstyle)
        self.use_didn = bool(use_didn)
        self.didn_mode = didn_mode

        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=stride_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        num_patches = (input_resolution // patch_size) ** 2
        self.positional_embedding = nn.Parameter(scale * torch.randn(num_patches + 1, width))
        self.ln_pre = nn.LayerNorm(width, eps=1e-5)
        self.transformer = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width, eps=1e-5)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        if self.use_mixstyle:
            self.mixstyle1 = PatchMixStyle(p=0.5, alpha=0.3)
            self.mixstyle2 = PatchMixStyle(p=0.5, alpha=0.3)
        else:
            self.mixstyle1 = None
            self.mixstyle2 = None

        # Deep Stage-4 (blocks 9, 10, 11) Spatial-DIDN: either "entry" (1 per block) or "replace_ln" (replaces BOTH ln_1 & ln_2 = 2 per block)
        self.deep_block_indices = (9, 10, 11)
        if self.use_didn and self.didn_mode == "replace_ln":
            self.spatial_didns = nn.ModuleDict()
            for b_idx in self.deep_block_indices:
                self.spatial_didns[f"{b_idx}_ln1"] = SpatialDIDN(
                    num_features=width, num_domains=num_domains, gate_hidden=gate_hidden, init_gate=0.38
                )
                self.spatial_didns[f"{b_idx}_ln2"] = SpatialDIDN(
                    num_features=width, num_domains=num_domains, gate_hidden=gate_hidden, init_gate=0.38
                )
        elif self.use_didn and self.didn_mode == "didn_ln":
            self.spatial_didns = nn.ModuleDict()
            for b_idx in self.deep_block_indices:
                self.spatial_didns[f"{b_idx}_ln1"] = DIDNLayerNorm(
                    num_features=width, num_domains=num_domains, gate_hidden=gate_hidden, init_gate=0.85
                )
                self.spatial_didns[f"{b_idx}_ln2"] = DIDNLayerNorm(
                    num_features=width, num_domains=num_domains, gate_hidden=gate_hidden, init_gate=0.85
                )
        elif self.use_didn:
            self.spatial_didns = nn.ModuleDict({
                str(b_idx): SpatialDIDN(
                    num_features=width,
                    num_domains=num_domains,
                    gate_hidden=gate_hidden,
                )
                for b_idx in self.deep_block_indices
            })
        else:
            self.spatial_didns = None

    def _interpolate_pos(self, gh, gw, dtype):
        pos = self.positional_embedding.float()
        N = gh * gw
        orig_N = pos.shape[0] - 1
        if N == orig_N and gh == gw:
            return pos.unsqueeze(0).to(dtype)
        cls_pos = pos[:1]
        patch_pos = pos[1:]
        orig_side = int(math.sqrt(orig_N))
        patch_pos = patch_pos.reshape(1, orig_side, orig_side, self.width).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, N, self.width)
        return torch.cat([cls_pos.unsqueeze(0), patch_pos], dim=1).to(dtype)

    def forward(self, x, enable_style_aug=True, record_didn_aux=True):
        B = x.shape[0]
        x = self.conv1(x)
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(B, self.width, -1).permute(0, 2, 1)

        cls = self.class_embedding.to(x.dtype).unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self._interpolate_pos(gh, gw, x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # [1+N, B, width]
        x11_cls = None

        for idx, block in enumerate(self.transformer):
            if self.spatial_didns is not None and self.didn_mode == "replace_ln" and f"{idx}_ln1" in self.spatial_didns:
                x = block.forward_replace_ln(
                    x,
                    gh,
                    gw,
                    self.spatial_didns[f"{idx}_ln1"],
                    self.spatial_didns[f"{idx}_ln2"],
                    record_aux=(self.training and record_didn_aux),
                )
            elif self.spatial_didns is not None and self.didn_mode == "didn_ln" and f"{idx}_ln1" in self.spatial_didns:
                x = block.forward_didn_ln(
                    x,
                    gh,
                    gw,
                    self.spatial_didns[f"{idx}_ln1"],
                    self.spatial_didns[f"{idx}_ln2"],
                    record_aux=(self.training and record_didn_aux),
                )
            else:
                if self.spatial_didns is not None and str(idx) in self.spatial_didns:
                    x = self.spatial_didns[str(idx)].forward_tokens(
                        x, gh, gw, record_aux=(self.training and record_didn_aux)
                    )
                x = block(x)

            if self.use_mixstyle and enable_style_aug and self.training:
                if idx == 2 and self.mixstyle1 is not None:
                    x = self.mixstyle1(x, gh, gw)
                elif idx == 5 and self.mixstyle2 is not None:
                    x = self.mixstyle2(x, gh, gw)

            if idx == 10:
                x11_cls = x[0, :, :]  # Block-11 CLS [B, 768]

        x12_cls = self.ln_post(x[0, :, :])                 # Block-12 CLS [B, 768]
        x_proj = x12_cls @ self.proj.to(x12_cls.dtype)     # CLIP 512-d joint embedding [B, 512]
        return x11_cls, x12_cls, x_proj


class CLIPTextEncoder(nn.Module):
    """Frozen OpenAI CLIP 12-Layer Causal Text Transformer."""

    def __init__(self, context_length=77, vocab_size=49408, width=512, heads=8, layers=12, embed_dim=512):
        super().__init__()
        self.context_length = context_length
        self.width = width
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))

        mask = torch.empty(context_length, context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        self.transformer = nn.ModuleList([
            ResidualAttentionBlock(width, heads, attn_mask=mask) for _ in range(layers)
        ])
        self.ln_final = nn.LayerNorm(width, eps=1e-5)
        self.text_projection = nn.Parameter(torch.empty(width, embed_dim))

    def encode_prompts(self, prompts, tokenized_prompts):
        # prompts: [B, 77, 512], tokenized_prompts: [B or 1, 77]
        x = prompts + self.positional_embedding.to(prompts.dtype)
        x = x.permute(1, 0, 2)  # [77, B, 512]
        for block in self.transformer:
            x = block(x)
        x = x.permute(1, 0, 2)  # [B, 77, 512]
        x = self.ln_final(x)

        if tokenized_prompts.shape[0] == 1 and x.shape[0] > 1:
            eot_idx = int(tokenized_prompts[0].argmax().item())
            sent = x[:, eot_idx, :]
        else:
            eot_indices = tokenized_prompts.argmax(dim=-1)
            sent = x[torch.arange(x.shape[0], device=x.device), eot_indices]
        return sent @ self.text_projection.to(sent.dtype)

    def encode_text(self, texts):
        tokens = tokenize(texts, context_length=self.context_length).to(self.positional_embedding.device)
        prompts = self.token_embedding(tokens)
        return self.encode_prompts(prompts, tokens)


class PromptLearner(nn.Module):
    """Learns per-ID text anchor tokens: 'A photo of a [X1] [X2] [X3] [X4] person.'"""

    def __init__(self, num_classes, token_embedding, n_cls_ctx=4):
        super().__init__()
        ctx_init = "A photo of a X X X X person."
        tokenized = tokenize(ctx_init)  # [1, 77]
        with torch.no_grad():
            embedding = token_embedding(tokenized).float()

        # Tokens: [SOT(0), a(1), photo(2), of(3), a(4), x(5), x(6), x(7), x(8), person(9), .(10), EOT(11), ...]
        n_prefix = 5  # SOT + "a photo of a"
        self.register_buffer("tokenized_prompts", tokenized)
        self.register_buffer("token_prefix", embedding[:, :n_prefix, :])
        self.register_buffer("token_suffix", embedding[:, n_prefix + n_cls_ctx :, :])

        cls_vectors = torch.empty(num_classes, n_cls_ctx, embedding.shape[-1], dtype=torch.float32)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)
        self.num_classes = num_classes
        self.n_cls_ctx = n_cls_ctx

    def forward(self, labels):
        ctx = self.cls_ctx[labels]  # [B, 4, 512]
        B = labels.shape[0]
        prefix = self.token_prefix.expand(B, -1, -1).to(ctx.dtype)
        suffix = self.token_suffix.expand(B, -1, -1).to(ctx.dtype)
        return torch.cat([prefix, ctx, suffix], dim=1)


class CLIPPRIDEModel(nn.Module):
    """Unified Single-Backbone CLIP-PRIDE Model."""

    def __init__(
        self,
        num_classes,
        pretrain_path,
        num_domains=3,
        stride_size=16,
        use_mixstyle=True,
        use_didn=True,
        didn_mode="entry",
        gate_hidden=128,
        neck_feat="before",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.neck_feat = neck_feat
        self.in_planes = 768
        self.in_planes_proj = 512

        self.image_encoder = VisionTransformerCLIPPRIDE(
            input_resolution=224,
            patch_size=16,
            stride_size=stride_size,
            width=768,
            layers=12,
            heads=12,
            output_dim=512,
            use_mixstyle=use_mixstyle,
            use_didn=use_didn,
            didn_mode=didn_mode,
            num_domains=num_domains,
            gate_hidden=gate_hidden,
        )
        self.text_encoder = CLIPTextEncoder()
        self._load_full_clip(pretrain_path)

        # Freeze text encoder permanently (anchors stay fixed in CLIP 400M language manifold)
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)

        self.prompt_learner = PromptLearner(num_classes, self.text_encoder.token_embedding)

        # Stage-1 GRL domain de-biaser on text prompt features (removes source-domain bias from anchors)
        self.text_grl = GradientReversal(alpha=0.1)
        self.text_domain_clf = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_domains),
        )

        # Stage-2 CLS-level spherical GRL domain discriminator (closes the [CLS] residual loophole!)
        self.use_didn = bool(use_didn)
        if self.use_didn:
            self.cls_grl = GradientReversal(alpha=0.0)
            self.cls_domain_clf = nn.Sequential(
                nn.Linear(512, gate_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden, num_domains),
            )
        else:
            self.cls_grl = None
            self.cls_domain_clf = None

        # Dual BNNecks & Classifiers (768-d ViT feature & 512-d CLIP projected feature, matching CLIP-ReID/FGDI)
        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.classifier = nn.Linear(self.in_planes, num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.classifier_proj = nn.Linear(self.in_planes_proj, num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

    def _load_full_clip(self, path):
        sd = torch.load(path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]

        # 1. Load Vision Encoder + visual_projection (transpose HF Linear [512, 768] -> [768, 512])
        vis_sd = {}
        vis_sd["conv1.weight"] = sd["vision_model.embeddings.patch_embedding.weight"].float()
        vis_sd["class_embedding"] = sd["vision_model.embeddings.class_embedding"].float()
        vis_sd["positional_embedding"] = sd["vision_model.embeddings.position_embedding.weight"].float()
        pre_ln = "vision_model.pre_layrnorm" if "vision_model.pre_layrnorm.weight" in sd else "vision_model.pre_layernorm"
        vis_sd["ln_pre.weight"] = sd[f"{pre_ln}.weight"].float()
        vis_sd["ln_pre.bias"] = sd[f"{pre_ln}.bias"].float()
        vis_sd["ln_post.weight"] = sd["vision_model.post_layernorm.weight"].float()
        vis_sd["ln_post.bias"] = sd["vision_model.post_layernorm.bias"].float()
        vis_sd["proj"] = sd["visual_projection.weight"].float().t().contiguous()  # [768, 512]

        for i in range(12):
            p = f"vision_model.encoder.layers.{i}"
            t = f"transformer.{i}"
            vis_sd[f"{t}.attn.in_proj_weight"] = torch.cat([
                sd[f"{p}.self_attn.q_proj.weight"].float(),
                sd[f"{p}.self_attn.k_proj.weight"].float(),
                sd[f"{p}.self_attn.v_proj.weight"].float(),
            ], dim=0)
            vis_sd[f"{t}.attn.in_proj_bias"] = torch.cat([
                sd[f"{p}.self_attn.q_proj.bias"].float(),
                sd[f"{p}.self_attn.k_proj.bias"].float(),
                sd[f"{p}.self_attn.v_proj.bias"].float(),
            ], dim=0)
            vis_sd[f"{t}.attn.out_proj.weight"] = sd[f"{p}.self_attn.out_proj.weight"].float()
            vis_sd[f"{t}.attn.out_proj.bias"] = sd[f"{p}.self_attn.out_proj.bias"].float()
            vis_sd[f"{t}.ln_1.weight"] = sd[f"{p}.layer_norm1.weight"].float()
            vis_sd[f"{t}.ln_1.bias"] = sd[f"{p}.layer_norm1.bias"].float()
            vis_sd[f"{t}.mlp.c_fc.weight"] = sd[f"{p}.mlp.fc1.weight"].float()
            vis_sd[f"{t}.mlp.c_fc.bias"] = sd[f"{p}.mlp.fc1.bias"].float()
            vis_sd[f"{t}.mlp.c_proj.weight"] = sd[f"{p}.mlp.fc2.weight"].float()
            vis_sd[f"{t}.mlp.c_proj.bias"] = sd[f"{p}.mlp.fc2.bias"].float()
            vis_sd[f"{t}.ln_2.weight"] = sd[f"{p}.layer_norm2.weight"].float()
            vis_sd[f"{t}.ln_2.bias"] = sd[f"{p}.layer_norm2.bias"].float()

        expected_vis = [
            k for k in self.image_encoder.state_dict().keys()
            if not k.startswith("spatial_didns.") and not k.startswith("mixstyle")
        ]
        assert set(expected_vis) == set(vis_sd.keys()), f"Vision key mismatch: {set(expected_vis) ^ set(vis_sd.keys())}"
        self.image_encoder.load_state_dict(vis_sd, strict=False)
        if self.image_encoder.use_didn and self.image_encoder.didn_mode == "replace_ln":
            for b_idx in self.image_encoder.deep_block_indices:
                blk = self.image_encoder.transformer[b_idx]
                self.image_encoder.spatial_didns[f"{b_idx}_ln1"].weight.data.copy_(blk.ln_1.weight.data)
                self.image_encoder.spatial_didns[f"{b_idx}_ln1"].bias.data.copy_(blk.ln_1.bias.data)
                self.image_encoder.spatial_didns[f"{b_idx}_ln2"].weight.data.copy_(blk.ln_2.weight.data)
                self.image_encoder.spatial_didns[f"{b_idx}_ln2"].bias.data.copy_(blk.ln_2.bias.data)

        # 2. Load Text Encoder + text_projection (transpose HF Linear [512, 512] -> [512, 512].T!)
        txt_sd = {}
        txt_sd["token_embedding.weight"] = sd["text_model.embeddings.token_embedding.weight"].float()
        txt_sd["positional_embedding"] = sd["text_model.embeddings.position_embedding.weight"].float()
        txt_sd["ln_final.weight"] = sd["text_model.final_layer_norm.weight"].float()
        txt_sd["ln_final.bias"] = sd["text_model.final_layer_norm.bias"].float()
        txt_sd["text_projection"] = sd["text_projection.weight"].float().t().contiguous()  # [512, 512]

        for i in range(12):
            p = f"text_model.encoder.layers.{i}"
            t = f"transformer.{i}"
            txt_sd[f"{t}.attn.in_proj_weight"] = torch.cat([
                sd[f"{p}.self_attn.q_proj.weight"].float(),
                sd[f"{p}.self_attn.k_proj.weight"].float(),
                sd[f"{p}.self_attn.v_proj.weight"].float(),
            ], dim=0)
            txt_sd[f"{t}.attn.in_proj_bias"] = torch.cat([
                sd[f"{p}.self_attn.q_proj.bias"].float(),
                sd[f"{p}.self_attn.k_proj.bias"].float(),
                sd[f"{p}.self_attn.v_proj.bias"].float(),
            ], dim=0)
            txt_sd[f"{t}.attn.out_proj.weight"] = sd[f"{p}.self_attn.out_proj.weight"].float()
            txt_sd[f"{t}.attn.out_proj.bias"] = sd[f"{p}.self_attn.out_proj.bias"].float()
            txt_sd[f"{t}.ln_1.weight"] = sd[f"{p}.layer_norm1.weight"].float()
            txt_sd[f"{t}.ln_1.bias"] = sd[f"{p}.layer_norm1.bias"].float()
            txt_sd[f"{t}.mlp.c_fc.weight"] = sd[f"{p}.mlp.fc1.weight"].float()
            txt_sd[f"{t}.mlp.c_fc.bias"] = sd[f"{p}.mlp.fc1.bias"].float()
            txt_sd[f"{t}.mlp.c_proj.weight"] = sd[f"{p}.mlp.fc2.weight"].float()
            txt_sd[f"{t}.mlp.c_proj.bias"] = sd[f"{p}.mlp.fc2.bias"].float()
            txt_sd[f"{t}.ln_2.weight"] = sd[f"{p}.layer_norm2.weight"].float()
            txt_sd[f"{t}.ln_2.bias"] = sd[f"{p}.layer_norm2.bias"].float()

        self.text_encoder.load_state_dict(txt_sd, strict=True)
        print(f"[CLIP-PRIDE] Loaded ALL {len(vis_sd)} Vision tensors + ALL {len(txt_sd)} Text tensors (100% CLIP dual-encoder verified)!")

    def update_grl_alpha(self, current_iter, total_iters):
        progress = min(current_iter / max(total_iters, 1), 1.0)
        alpha = dann_alpha_schedule(progress)
        for m in self.image_encoder.modules():
            if isinstance(m, DIDN):
                m.set_grl_alpha(alpha)
        if self.cls_grl is not None:
            self.cls_grl.alpha = alpha
        return alpha

    def get_text_features(self, labels, return_domain_logits=False):
        prompts = self.prompt_learner(labels)
        text_feat = self.text_encoder.encode_prompts(prompts, self.prompt_learner.tokenized_prompts)
        if return_domain_logits:
            with torch.cuda.amp.autocast(enabled=False):
                tf_norm = F.normalize(text_feat.float(), p=2, dim=1)
                dom_logits = self.text_domain_clf(self.text_grl(tf_norm))
            return text_feat, dom_logits
        return text_feat

    def extract_frozen_image_proj(self, x):
        _, _, x_proj = self.image_encoder(x, enable_style_aug=False, record_didn_aux=False)
        return x_proj

    def forward(self, x):
        if self.training:
            x11, x12, x_proj = self.image_encoder(x, enable_style_aug=True, record_didn_aux=True)

            didn_outputs = []
            for m in self.image_encoder.modules():
                if isinstance(m, DIDN) and m._aux is not None:
                    didn_outputs.append(m._aux)
                    m._aux = None

            if self.use_didn and self.cls_domain_clf is not None:
                with torch.cuda.amp.autocast(enabled=False):
                    cls_norm = F.normalize(x_proj.float(), p=2, dim=1)
                    cls_dom_logits = self.cls_domain_clf(self.cls_grl(cls_norm))
                didn_outputs.append({
                    "domain_logits": cls_dom_logits,
                    "gate": None,
                })

            feat = self.bottleneck(x12)
            feat_proj = self.bottleneck_proj(x_proj)
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)

            return {
                "scores": [cls_score, cls_score_proj],
                "feats": [x11, x12, x_proj],
                "img_feature_proj": x_proj,
                "didn_outputs": didn_outputs,
            }
        else:
            _, x12, x_proj = self.image_encoder(x, enable_style_aug=False, record_didn_aux=False)
            if self.neck_feat == "after":
                feat = self.bottleneck(x12)
                feat_proj = self.bottleneck_proj(x_proj)
                return torch.cat([feat, feat_proj], dim=1)
            return torch.cat([x12, x_proj], dim=1)
