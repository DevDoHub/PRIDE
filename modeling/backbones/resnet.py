# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import math
import os

import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, last_stride=2, block=Bottleneck, layers=[3, 4, 6, 3]):
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # self.relu = nn.ReLU(inplace=True)   # add missed relu
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(
            block, 512, layers[3], stride=last_stride)
        
        self.global_local_encoder_4 = GlobalLocalEncoder(in_channels=1024, mid_channels=1024, num_domains=2)
        # self.global_local_encoder_3 = GlobalLocalEncoder(in_channels=1024, mid_channels=1024, num_domains=2)


    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        # x = self.relu(x)    # add missed relu
        x = self.maxpool(x)

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        # F_inv_4, F_spe_4 = self.global_local_encoder_4(x)
        # # 计算并缓存当前 batch 的参数相似度，供外部 loss 使用
        # ws_4 = self.global_local_encoder_4.weight_similarity_loss()
        x = self.layer4(x)

        # return x, F_inv_4, F_spe_4, ws_4
        return x
    ''' # visualize layer2 feature maps for the first sample once
        # if not hasattr(self, "_vis_layer2_done"):
        #     self._vis_layer2_done = True
        #     try:
        #         self._save_feature_maps(x, save_path=os.path.join("logs", "layer2_feat0.png"))
        #     except Exception as e:
        #         print("Failed to save layer2 feature maps:", e)'''


    @staticmethod
    def _save_feature_maps(feat, save_path, n_cols=16):
        """Save first several channels of the first sample as separate images.

        feat: (N, C, H, W), we use feat[0].
        """
        if feat.dim() != 4 or feat.size(0) == 0:
            return
        fmap = feat[0].detach().cpu()  # (C,H,W)
        C, H, W = fmap.shape
        # only visualize first 20 channels
        C_vis = min(C, 20)

        side = max(H, W)
        base_dir = os.path.dirname(save_path) or "."
        base_name, ext = os.path.splitext(os.path.basename(save_path))
        os.makedirs(base_dir, exist_ok=True)

        for idx in range(180, 200):
            ch = fmap[idx].unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
            ch = F.interpolate(ch, size=(side, side), mode="bilinear", align_corners=False)[0, 0]
            ch_min = ch.min()
            ch_max = ch.max()
            if (ch_max - ch_min) > 0:
                ch = (ch - ch_min) / (ch_max - ch_min)
                ch = ch.pow(0.7)
            out_path = os.path.join(base_dir, f"{base_name}_ch{idx:02d}{ext or '.png'}")
            plt.figure(figsize=(3, 3))
            plt.imshow(ch.numpy(), cmap="inferno", aspect="auto")
            plt.axis("off")
            plt.tight_layout(pad=0.05)
            plt.savefig(out_path, dpi=200)
            plt.close()

    def load_param(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            if 'fc' in i:
                continue
            self.state_dict()[i].copy_(param_dict[i])

    def random_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

class GlobalLocalEncoder(nn.Module):
    """
    F -> F_inv, F_spe
    F: (N, C, H, W)
    domain_ids: (N,) in [0, num_domains-1]
    """
    def __init__(self, in_channels, mid_channels, num_domains):
        super().__init__()
        # f(g,s): 共享结构，global branch
        self.global_branch = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        # f_k(l,s): K 个本地分支，不共享参数
        # self.local_branches = nn.ModuleList([
        #     nn.Sequential(
        #         nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
        #         nn.BatchNorm2d(mid_channels),
        #         nn.ReLU(inplace=True),
        #     ) for _ in range(num_domains)
        # ])
        # self.num_domains = num_domains
        self.local_branches = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
    # def forward(self, F, domain_ids):
        )
    def forward(self, F):
        # F_inv: 全局分支
        F_inv = self.global_branch(F)
        # 这里示例：简单把所有 local branch 的输出求平均，作为 F_spe
        F_spe = self.local_branches(F)
        # F_spe: 按样本选择对应的 local branch
        # F_spe = torch.zeros_like(F_inv)
        # for k in range(self.num_domains):
        #     mask = (domain_ids == k)
        #     if mask.any():
        #         F_spe[mask] = self.local_branches[k](F[mask])
        return F_inv, F_spe

    def weight_similarity_loss(self):
        """按照
        L_ws = 1/(K*S) \sum_k \sum_s cosine(θ(g,s), θ_k(l,s))

        当前实现只有 1 个 local branch（K = 1），
        所以这里将 global_branch 的所有参数拼成一个向量 θ(g)，
        将唯一的 local_branch 的所有参数拼成一个向量 θ(l)，
        计算一次 cosine(θ(g), θ(l)) 作为 L_ws。
        如果你希望作为损失最小化，可以在外面加负号或 (1 - cos)。
        """

        # θ(g): global branch 的所有参数拼接成一个向量
        theta_g = []
        for p in self.global_branch.parameters():
            if p.requires_grad:
                theta_g.append(p.view(-1))
        theta_g = torch.cat(theta_g, dim=0)  # (D,)

        # 单位化
        theta_g = F.normalize(theta_g, dim=0, eps=1e-8)

        # 唯一一个 local branch 的参数向量 θ(l)
        theta_l = []
        for p in self.local_branches.parameters():
            if p.requires_grad:
                theta_l.append(p.view(-1))
        if len(theta_l) == 0:
            return theta_g.new_tensor(0.0)

        theta_l = torch.cat(theta_l, dim=0)
        theta_l = F.normalize(theta_l, dim=0, eps=1e-8)

        # cosine(θ(g), θ(l))，标量
        L_ws = (theta_g * theta_l).sum()
        return L_ws


def loss_inv(D, F_inv, labels, feat_transform=None):
    """
    实现:
    L_inv = - 1/S * sum_s max_k log D_{c_s,s}( f(g,s)(F_inv^{k,s}) )

    参数:
        D: 判别器模块, 输入特征 -> logits, 形状 (batch, C)
        F_inv: 张量, 形状 (K, S, D_feat) 或 (K, S, C, H, W) 都行
        labels: 长度为 S 的 LongTensor, 每个样本的 c_s (类别/域标签)
        feat_transform: 可选函数, 对每个 F_inv^{k,s} 做 f(g,s) 变换.
                        如果不用, 可以传 None.

    返回:
        标量 loss_inv (需要最小化)
    """
    K = F_inv.size(0)
    S = F_inv.size(1)

    # 把 F_inv 展平成向量特征: (K, S, D_feat)
    if F_inv.dim() > 3:
        # 比如 (K, S, C, H, W)
        F_flat = F_inv.view(K, S, -1)
    else:
        F_flat = F_inv  # 已经是 (K, S, D_feat)

    # 应用 f(g,s)，如果给了的话
    if feat_transform is not None:
        # 按 (K*S, D_feat) 统一处理
        F_flat_ksd = F_flat.view(K * S, -1)
        F_flat_ksd = feat_transform(F_flat_ksd)
        F_flat = F_flat_ksd.view(K, S, -1)

    # 判别器 D: 输入 (K*S, D_feat) -> (K*S, C)
    F_input = F_flat.view(K * S, -1)
    logits = D(F_input)                    # (K*S, C)
    log_probs = F.log_softmax(logits, dim=-1)
    log_probs = log_probs.view(K, S, -1)   # (K, S, C)

    # 取出每个样本 s 的 c_s 那一维: 结果 (K, S)
    labels = labels.view(1, S, 1).expand(K, S, 1)  # (K, S, 1)
    log_p_cs = log_probs.gather(-1, labels).squeeze(-1)  # (K, S)

    # 对每个样本 s, 在 k 上取最大值: max_k log D_{c_s,s}(...)
    max_log_p_cs, _ = log_p_cs.max(dim=0)  # (S,)

    # 按公式: L_inv = - 1/S * sum_s max_k log p
    loss = - max_log_p_cs.mean()
    return loss

