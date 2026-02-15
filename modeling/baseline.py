# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch
from torch import nn
import torch.nn.functional as F

from .backbones.resnet import ResNet, BasicBlock, Bottleneck, ResNet_agg, Bottleneck_agg, Bottleneck_agg_bn, Bottleneck_agg_in
from .backbones.senet import SENet, SEResNetBottleneck, SEBottleneck, SEResNeXtBottleneck
from .backbones.resnet_ibn_a import resnet50_ibn_a


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class ChannelGateMLP(nn.Module):
    """CGEA (Channel-Gated Expert Aggregation) 核心模块
    
    替代META的标量affine权重预测 (53→512→1) 为通道级门控向量。
    每个通道可以独立选择信任哪个Expert，实现细粒度的知识组合。
    
    输入: [EMD距离向量 (N, 53) ; f_agg域无关内容特征 (N, 2048)] 拼接 → (N, 2101)
    输出: 通道级门控logits (N, channel_dim=2048) — 未经softmax，外部处理
    
    与SE-Net的关键区别:
    - SE-Net: 单网络内通道注意力（"哪些通道重要"）
    - CGEA: 跨Expert通道级选择（"该通道用哪个Expert的版本"）
    - 输入包含域统计(EMD) + 域无关内容(f_agg)两个互补信号
    """
    def __init__(self, emd_dim=53, content_dim=2048, hidden_dim=256, channel_dim=2048, dropout=0.3):
        super(ChannelGateMLP, self).__init__()
        input_dim = emd_dim + content_dim  # 53 + 2048 = 2101
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, channel_dim)
        )
        # 初始化为接近零，使初始门控接近均匀分布
        nn.init.kaiming_normal_(self.gate[0].weight, mode='fan_out')
        nn.init.constant_(self.gate[0].bias, 0)
        nn.init.zeros_(self.gate[3].weight)
        nn.init.zeros_(self.gate[3].bias)
    
    def forward(self, emd, f_agg):
        """
        Args:
            emd: EMD距离向量 (N, emd_dim)  — 域相关性信号
            f_agg: 域无关内容特征 (N, content_dim) — 来自base_agg的GAP特征
        Returns:
            通道级门控logits (N, channel_dim)，未经softmax
        """
        x = torch.cat([emd, f_agg], dim=-1)  # (N, emd_dim + content_dim)
        return self.gate(x)


class Baseline(nn.Module):
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat, model_name, pretrain_choice, num_domains=2, num_experts=3, domain_num_classes=None, cgea_hidden_dim=256, cgea_warmup_iters=500, cgea_k3_prob=0.3, cdves_enabled=False):
        super(Baseline, self).__init__()
        
        # 存储expert数量
        self.num_experts = num_experts
        self.cgea_hidden_dim = cgea_hidden_dim
        
        # CGEA 加固措施参数
        self.cgea_warmup_iters = cgea_warmup_iters  # 前N个iter用均匀权重，不训练门控MLP
        self.cgea_k3_prob = cgea_k3_prob  # 训练时以此概率聚合K=3
        self.cdves_enabled = cdves_enabled  # 是否启用CDVES
        self._cgea_iter_count = 0  # 训练迭代计数器
        
        # Store domain-specific class numbers
        # domain_num_classes: [num_classes_domain0, num_classes_domain1, num_classes_domain2]
        # If not provided, fall back to using global num_classes for all experts
        self.domain_num_classes = domain_num_classes if domain_num_classes is not None else [num_classes] * num_experts
        
        if model_name == 'resnet18':
            self.in_planes = 512
            self.base = ResNet(last_stride=last_stride, 
                               block=BasicBlock, 
                               layers=[2, 2, 2, 2])
        elif model_name == 'resnet34':
            self.in_planes = 512
            self.base = ResNet(last_stride=last_stride,
                               block=BasicBlock,
                               layers=[3, 4, 6, 3])
        elif model_name == 'resnet50':
            self.base = ResNet(last_stride=last_stride,
                               block=Bottleneck,
                               layers=[3, 4, 6, 3])
            self.base_agg = ResNet_agg(last_stride=last_stride,
                               block=Bottleneck_agg,
                               layers=[3, 4, 6, 3])
        elif model_name == 'resnet101':
            self.base = ResNet(last_stride=last_stride,
                               block=Bottleneck, 
                               layers=[3, 4, 23, 3])
        elif model_name == 'resnet152':
            self.base = ResNet(last_stride=last_stride, 
                               block=Bottleneck,
                               layers=[3, 8, 36, 3])
            
        elif model_name == 'se_resnet50':
            self.base = SENet(block=SEResNetBottleneck, 
                              layers=[3, 4, 6, 3], 
                              groups=1, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride) 
        elif model_name == 'se_resnet101':
            self.base = SENet(block=SEResNetBottleneck, 
                              layers=[3, 4, 23, 3], 
                              groups=1, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride)
        elif model_name == 'se_resnet152':
            self.base = SENet(block=SEResNetBottleneck, 
                              layers=[3, 8, 36, 3],
                              groups=1, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride)  
        elif model_name == 'se_resnext50':
            self.base = SENet(block=SEResNeXtBottleneck,
                              layers=[3, 4, 6, 3], 
                              groups=32, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride) 
        elif model_name == 'se_resnext101':
            self.base = SENet(block=SEResNeXtBottleneck,
                              layers=[3, 4, 23, 3], 
                              groups=32, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride)
        elif model_name == 'senet154':
            self.base = SENet(block=SEBottleneck, 
                              layers=[3, 8, 36, 3],
                              groups=64, 
                              reduction=16,
                              dropout_p=0.2, 
                              last_stride=last_stride)
        elif model_name == 'resnet50_ibn_a':
            self.base = resnet50_ibn_a(last_stride)

        if pretrain_choice == 'imagenet' and model_path:
            self.base.load_param(model_path)
            print('Loading pretrained ImageNet model for base......')
            # 为 base_agg 也加载预训练参数
            if hasattr(self, 'base_agg'):
                self.base_agg.load_param(model_path)
                print('Loading pretrained ImageNet model for base_agg......')

        self.gap = nn.AdaptiveAvgPool2d(1)
        # self.gap = nn.AdaptiveMaxPool2d(1)
        self.num_classes = num_classes
        self.num_domains = int(num_domains) if num_domains is not None else 2
        self.neck = neck
        self.neck_feat = neck_feat
        
        # 防止过度拟合的特征Dropout
        self.feature_dropout = nn.Dropout(p=0.2)  # 适度dropout，增强泛化

        # 融合 invariant feature 和 style feature 的 FC
        # 输入为 cat(F_inv, F_sty)，维度是 2 * in_planes，输出保持 in_planes 维
        self.style_fuse = nn.Linear(self.in_planes * 2, self.in_planes)
        self.style_fuse.apply(weights_init_kaiming)

        if self.neck == 'no':
            self.classifier = nn.Linear(self.in_planes, self.num_classes)
            # self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)     # new add by luo
            # self.classifier.apply(weights_init_classifier)  # new add by luo
        elif self.neck == 'bnneck':
            self.bottleneck = nn.BatchNorm1d(self.in_planes)
            self.bottleneck.bias.requires_grad_(False)  # no shift
            self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
            self.domain_classifier = nn.Linear(self.in_planes, self.num_domains, bias=False)  # domain classifier for MMC

            self.bottleneck.apply(weights_init_kaiming)
            self.classifier.apply(weights_init_classifier)

        # 融合 F_inv 和 F_spe_norm 的 1x1 Conv，输入 2048 通道，输出 1024 通道
        self.fuse_conv = nn.Conv2d(1024 * 2, 1024, kernel_size=1, bias=False)
        self.fuse_conv.apply(weights_init_kaiming)
        
        # 简化版风格增强：历史上只支持 2-domain，这里保留字段以兼容旧 checkpoint
        self.style_bn_0 = nn.BatchNorm1d(self.in_planes, affine=False)  # domain 0 (legacy)
        self.style_bn_1 = nn.BatchNorm1d(self.in_planes, affine=False)  # domain 1 (legacy)
        
        # === META multi-expert components ===
        # Expert-specific classifiers with DOMAIN-SPECIFIC number of classes
        # Expert1 for domain 0, Expert2 for domain 1, Expert3 for domain 2
        num_classes_expert1 = self.domain_num_classes[0] if len(self.domain_num_classes) > 0 else num_classes
        num_classes_expert2 = self.domain_num_classes[1] if len(self.domain_num_classes) > 1 else num_classes
        num_classes_expert3 = self.domain_num_classes[2] if len(self.domain_num_classes) > 2 else num_classes
        
        # ⭐ 关键修复：每个Expert需要独立的bottleneck BN ⭐
        # META原始代码：self.heads_Expert1 = build_heads(cfg, ...)，每个head有自己的BN
        # 不同domain的数据有不同的分布，共享bottleneck BN会导致统计量污染
        if self.neck == 'bnneck':
            self.bottleneck_expert1 = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_expert1.bias.requires_grad_(False)
            self.bottleneck_expert1.apply(weights_init_kaiming)
            
            self.bottleneck_expert2 = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_expert2.bias.requires_grad_(False)
            self.bottleneck_expert2.apply(weights_init_kaiming)
            
            self.bottleneck_expert3 = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_expert3.bias.requires_grad_(False)
            self.bottleneck_expert3.apply(weights_init_kaiming)
            
            # ⭐ 关键修复：F_final需要独立的bottleneck BN ⭐
            # META原始代码：self.heads_F_final = build_heads(cfg)，有独立的BN
            # F_final是其他Expert的聚合，其特征分布与Aggregation不同
            self.bottleneck_f_final = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_f_final.bias.requires_grad_(False)
            self.bottleneck_f_final.apply(weights_init_kaiming)
            
            # ⭐ Aggregation需要独立的bottleneck BN ⭐
            # META原始代码：self.heads_agg = build_heads(cfg)，有独立的BN
            # Aggregation处理全局ID，其特征分布与Expert不同，需要独立的BN统计量
            self.bottleneck_agg = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_agg.bias.requires_grad_(False)
            self.bottleneck_agg.apply(weights_init_kaiming)
            
            # ⭐⭐⭐ 关键修复：推理时专用的 F_final head (对应META的 heads_F_finals) ⭐⭐⭐
            # META原始代码：
            #   self.heads_F_final = build_heads(cfg)   # 训练用
            #   self.heads_F_finals = build_heads(cfg)  # 推理专用！（注意复数s）
            # 
            # 为什么需要两个独立的head？
            # 1. 训练时的BN会被不同域数据"污染"（各域轮流训练）
            # 2. 推理时需要"干净"的BN统计量
            # 3. META代码中 heads_F_finals 只在推理时使用
            self.bottleneck_f_final_test = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_f_final_test.bias.requires_grad_(False)
            self.bottleneck_f_final_test.apply(weights_init_kaiming)
        
        self.classifier_expert1 = nn.Linear(self.in_planes, num_classes_expert1, bias=False) if self.neck == 'bnneck' else nn.Linear(self.in_planes, num_classes_expert1)
        self.classifier_expert2 = nn.Linear(self.in_planes, num_classes_expert2, bias=False) if self.neck == 'bnneck' else nn.Linear(self.in_planes, num_classes_expert2)
        self.classifier_expert3 = nn.Linear(self.in_planes, num_classes_expert3, bias=False) if self.neck == 'bnneck' else nn.Linear(self.in_planes, num_classes_expert3)
        
        # Apply initialization
        self.classifier_expert1.apply(weights_init_classifier)
        self.classifier_expert2.apply(weights_init_classifier)
        self.classifier_expert3.apply(weights_init_classifier)
        
        # ⭐ CGEA: Channel-Gated Expert Aggregation ⭐
        # 替代META的标量affine网络 (53→512→1) 为通道级门控MLP
        # 输入: [EMD距离(53) ; f_agg域无关内容(2048)] → 隐层 → 2048维通道门控
        # 每个通道可以独立选择信任哪个Expert，实现细粒度的知识组合
        self.channel_gate_expert1 = ChannelGateMLP(emd_dim=53, content_dim=self.in_planes, hidden_dim=self.cgea_hidden_dim, channel_dim=self.in_planes)
        self.channel_gate_expert2 = ChannelGateMLP(emd_dim=53, content_dim=self.in_planes, hidden_dim=self.cgea_hidden_dim, channel_dim=self.in_planes)
        self.channel_gate_expert3 = ChannelGateMLP(emd_dim=53, content_dim=self.in_planes, hidden_dim=self.cgea_hidden_dim, channel_dim=self.in_planes)
        
        # 固定温度 τ=1.0（不可学习）
        # 原因：可学习τ会被task loss迅速推到下界(0.1)，导致softmax退化为argmax
        # MLP输出的幅度本身已隐式控制softmax软硬程度，无需额外τ
        self.register_buffer('gate_temperature', torch.ones(1))
        
        # Loss functions for META
        self.mse_loss = nn.MSELoss(reduce=True, size_average=True)
        self.ranking_loss = nn.MarginRankingLoss(margin=0.0)
        
        # Pixel normalization (in-model normalization)
        pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
        pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)
        self.register_buffer('pixel_mean', pixel_mean)
        self.register_buffer('pixel_std', pixel_std)
        
        # Initialize BN statistics lists
        self.init_bn_lists()
        self.init_in_lists()
        
    def forward(self, x, domain_label=None, is_train=True):
        """
        Forward pass with META multi-expert architecture
        
        与META原始代码一致的完整实现：
        
        Training mode:
            1. Forward ALL 3 experts (收集IN统计量)
            2. Forward aggregation network  
            3. 收集BN统计量
            4. 根据domain_label确定当前Expert
            5. 计算F_final (聚合其他2个Experts的特征)
            6. 返回Expert, F_final, Aggregation的输出用于loss计算
        
        Inference mode:
            - Forward all experts
            - 使用EMD计算动态权重
            - 返回聚合特征
        """
        
        # Normalize input
        x = (x - self.pixel_mean) / self.pixel_std
        batch_size = x.size(0)
        
        if self.training:
            # ============ Step 1: Determine which expert to train ============
            if domain_label is not None and domain_label.numel() > 0:
                dominant_domain = int(torch.mode(domain_label)[0].item())
            else:
                dominant_domain = 0
            
            # ============ Step 2: Set BN modes ============
            # 关键：必须设置BN模式！
            # torch.no_grad()不会阻止BN更新running statistics
            # 只有当前Expert的BN应该在train mode（更新统计量）
            # 其他Experts的BN应该在eval mode（冻结统计量）
            self._set_expert_bn_mode(dominant_domain)
            
            # ============ Step 3: Forward ALL experts (收集IN统计量) ============
            # META原始代码forward所有3个experts来收集IN统计量
            # 为了节省内存，对其他experts使用torch.no_grad
            
            if dominant_domain == 0:
                # Expert1是当前训练的expert，需要梯度
                x_expert1 = self.base(x, ids=1)
                self.get_in_expert_list(1)
                
                # Expert2和Expert3用于计算F_final，不需要梯度
                with torch.no_grad():
                    x_expert2 = self.base(x, ids=2)
                    self.get_in_expert_list(2)
                    x_expert3 = self.base(x, ids=3)
                    self.get_in_expert_list(3)
                
                x_current_expert = x_expert1
                expert_id = 1
                
            elif dominant_domain == 1:
                # Expert2是当前训练的expert
                x_expert2 = self.base(x, ids=2)
                self.get_in_expert_list(2)
                
                with torch.no_grad():
                    x_expert1 = self.base(x, ids=1)
                    self.get_in_expert_list(1)
                    x_expert3 = self.base(x, ids=3)
                    self.get_in_expert_list(3)
                
                x_current_expert = x_expert2
                expert_id = 2
                
            else:  # dominant_domain == 2
                # Expert3是当前训练的expert
                x_expert3 = self.base(x, ids=3)
                self.get_in_expert_list(3)
                
                with torch.no_grad():
                    x_expert1 = self.base(x, ids=1)
                    self.get_in_expert_list(1)
                    x_expert2 = self.base(x, ids=2)
                    self.get_in_expert_list(2)
                
                x_current_expert = x_expert3
                expert_id = 3
            
            # ============ Step 4: Collect BN statistics ============
            self.get_bn_list()
            
            # ============ Step 5: Current Expert features and classification ============
            # ⭐ 关键修复：使用Expert-specific的bottleneck BN ⭐
            # ⭐ 重要：feat_expert_before_bn用于metric loss (与META原始NECK_FEAT:before一致)
            feat_expert_before_bn = self.gap(x_current_expert).view(batch_size, -1)
            if self.neck == 'bnneck':
                if expert_id == 1:
                    feat_expert = self.bottleneck_expert1(feat_expert_before_bn)
                elif expert_id == 2:
                    feat_expert = self.bottleneck_expert2(feat_expert_before_bn)
                else:
                    feat_expert = self.bottleneck_expert3(feat_expert_before_bn)
            else:
                feat_expert = feat_expert_before_bn
            feat_expert_cls = self.feature_dropout(feat_expert)
            
            if expert_id == 1:
                score_expert = self.classifier_expert1(feat_expert_cls)
            elif expert_id == 2:
                score_expert = self.classifier_expert2(feat_expert_cls)
            else:
                score_expert = self.classifier_expert3(feat_expert_cls)
            
            # ============ Step 6: Calculate F_final (CGEA: Channel-Gated Expert Aggregation) ============
            # CGEA: 替代META的标量权重，使用通道级门控向量
            # 输入: [EMD距离(53) ; f_agg域无关内容(2048)] → 通道级门控(2048)
            # EMD提供"域相关性"信号，f_agg提供"域无关内容"信号，两者互补
            # 数学等价性: GAP(gate ⊙ x) = gate ⊙ GAP(x)（因gate不含空间维度）
            # 因此在GAP特征上操作，节省内存且结果等价
            
            # Step 6a: 先计算f_agg作为CGEA的内容信号输入
            # f_agg来自base_agg(InstanceNorm)，独立于被聚合的Expert，无循环依赖
            x_agg = self.base_agg(self.base(x, ids=4))
            feat_agg_before_bn = self.gap(x_agg).view(batch_size, -1)
            # detach f_agg用于门控输入，避免门控梯度影响agg分支
            f_agg_for_gate = feat_agg_before_bn.detach()
            
            # Step 6b: CGEA 加固措施 — 迭代计数 & warmup / K=3 判断
            self._cgea_iter_count += 1
            is_warmup = self._cgea_iter_count <= self.cgea_warmup_iters
            # 非warmup阶段以cgea_k3_prob概率聚合全部3个Expert（缓解K=2训练 vs K=3推理不一致）
            use_k3 = (not is_warmup) and (torch.rand(1).item() < self.cgea_k3_prob)
            
            # Step 6c: 通道级门控计算
            # τ=1.0 固定，softmax软硬由MLP输出幅度隐式控制
            tau = self.gate_temperature  # fixed at 1.0
            
            # 所有3个Expert的GAP特征（detach切断对expert backbone的梯度）
            feat_e1 = self.gap(x_expert1).view(batch_size, -1).detach()
            feat_e2 = self.gap(x_expert2).view(batch_size, -1).detach()
            feat_e3 = self.gap(x_expert3).view(batch_size, -1).detach()
            
            # 计算所有3个Expert的EMD距离（K=3模式需要全部3个）
            EMD_expert1 = self._calculate_emd_distance_training(1)
            EMD_expert2 = self._calculate_emd_distance_training(2)
            EMD_expert3 = self._calculate_emd_distance_training(3)
            
            if is_warmup:
                # Warmup阶段：不使用门控MLP，直接用均匀权重(K=2)
                # 让backbone和head先稳定，门控MLP参数保持近零初始化
                if dominant_domain == 0:
                    gates = torch.ones(batch_size, 2, self.in_planes, device=x.device) * 0.5
                    feat_final_before_bn = 0.5 * feat_e2 + 0.5 * feat_e3
                elif dominant_domain == 1:
                    gates = torch.ones(batch_size, 2, self.in_planes, device=x.device) * 0.5
                    feat_final_before_bn = 0.5 * feat_e1 + 0.5 * feat_e3
                else:
                    gates = torch.ones(batch_size, 2, self.in_planes, device=x.device) * 0.5
                    feat_final_before_bn = 0.5 * feat_e1 + 0.5 * feat_e2
            elif use_k3:
                # K=3模式：聚合全部3个Expert（与推理一致）
                gate1 = self.channel_gate_expert1(EMD_expert1, f_agg_for_gate)
                gate2 = self.channel_gate_expert2(EMD_expert2, f_agg_for_gate)
                gate3 = self.channel_gate_expert3(EMD_expert3, f_agg_for_gate)
                gates = F.softmax(torch.stack([gate1, gate2, gate3], dim=1) / tau, dim=1)  # (N, 3, 2048)
                feat_final_before_bn = gates[:, 0] * feat_e1 + gates[:, 1] * feat_e2 + gates[:, 2] * feat_e3
            else:
                # K=2模式（默认）：只聚合非当前Expert
                if dominant_domain == 0:
                    gate2 = self.channel_gate_expert2(EMD_expert2, f_agg_for_gate)
                    gate3 = self.channel_gate_expert3(EMD_expert3, f_agg_for_gate)
                    gates = F.softmax(torch.stack([gate2, gate3], dim=1) / tau, dim=1)  # (N, 2, 2048)
                    feat_final_before_bn = gates[:, 0] * feat_e2 + gates[:, 1] * feat_e3
                elif dominant_domain == 1:
                    gate1 = self.channel_gate_expert1(EMD_expert1, f_agg_for_gate)
                    gate3 = self.channel_gate_expert3(EMD_expert3, f_agg_for_gate)
                    gates = F.softmax(torch.stack([gate1, gate3], dim=1) / tau, dim=1)
                    feat_final_before_bn = gates[:, 0] * feat_e1 + gates[:, 1] * feat_e3
                else:  # dominant_domain == 2
                    gate1 = self.channel_gate_expert1(EMD_expert1, f_agg_for_gate)
                    gate2 = self.channel_gate_expert2(EMD_expert2, f_agg_for_gate)
                    gates = F.softmax(torch.stack([gate1, gate2], dim=1) / tau, dim=1)
                    feat_final_before_bn = gates[:, 0] * feat_e1 + gates[:, 1] * feat_e2
            
            # F_final features (用于知识蒸馏loss)
            if self.neck == 'bnneck':
                # ⭐ 使用F_final独立的bottleneck BN ⭐
                feat_final = self.bottleneck_f_final(feat_final_before_bn)
            else:
                feat_final = feat_final_before_bn
            # F_final的分类使用aggregation的classifier (global IDs)
            score_final = self.classifier(feat_final)
            
            # ============ Step 7: Aggregation features (f_agg已在Step 6a计算) ============
            # x_agg和feat_agg_before_bn已在Step 6a中计算（为CGEA提供内容信号）
            if self.neck == 'bnneck':
                # ⭐ 使用Aggregation独立的bottleneck BN ⭐
                feat_agg = self.bottleneck_agg(feat_agg_before_bn)
            else:
                feat_agg = feat_agg_before_bn
            score_agg = self.classifier(feat_agg)
            
            # ============ Step 8: CDVES (可选，CDE实验时启用) ============
            feat_virtual_pred = None
            feat_virtual_target = None
            if self.cdves_enabled and not is_warmup:
                # 通过Dirichlet插值BN统计量合成虚拟域，训练门控网络适应未见域分布
                feat_e1_cdves = feat_e1  # 已在Step 6c中计算并detach
                feat_e2_cdves = feat_e2
                feat_e3_cdves = feat_e3
                
                # 采样Dirichlet混合系数 (α=0.5: 倾向少数域主导但有变化的混合)
                dirichlet = torch.distributions.Dirichlet(0.5 * torch.ones(3, device=x.device))
                lambda_mix = dirichlet.sample()  # (3,)
                
                # 虚拟域的"真实"目标: 按Dirichlet系数直接线性混合Expert特征
                feat_virtual_target = (lambda_mix[0] * feat_e1_cdves +
                                       lambda_mix[1] * feat_e2_cdves +
                                       lambda_mix[2] * feat_e3_cdves).detach()
                
                # 计算虚拟域EMD (使用插值BN统计量)
                virtual_emd1 = self._compute_virtual_emd(lambda_mix, expert_id=1)
                virtual_emd2 = self._compute_virtual_emd(lambda_mix, expert_id=2)
                virtual_emd3 = self._compute_virtual_emd(lambda_mix, expert_id=3)
                
                # 通道级门控用于虚拟域（梯度流经门控网络）
                v_gate1 = self.channel_gate_expert1(virtual_emd1, f_agg_for_gate)
                v_gate2 = self.channel_gate_expert2(virtual_emd2, f_agg_for_gate)
                v_gate3 = self.channel_gate_expert3(virtual_emd3, f_agg_for_gate)
                v_gates = F.softmax(torch.stack([v_gate1, v_gate2, v_gate3], dim=1) / tau, dim=1)
                
                # 虚拟域门控聚合特征 (梯度只流经门控网络)
                feat_virtual_pred = (v_gates[:, 0] * feat_e1_cdves +
                                     v_gates[:, 1] * feat_e2_cdves +
                                     v_gates[:, 2] * feat_e3_cdves)
            
            # ============ Step 9: Return ============
            return {
                'score_expert': score_expert,
                'score_final': score_final,
                'score_agg': score_agg,
                'feat_expert': feat_expert,
                'feat_final': feat_final,
                'feat_agg': feat_agg,
                'feat_expert_before_bn': feat_expert_before_bn,
                'feat_final_before_bn': feat_final_before_bn,
                'feat_agg_before_bn': feat_agg_before_bn,
                'feat_virtual_pred': feat_virtual_pred,
                'feat_virtual_target': feat_virtual_target,
                'gate_temperature': tau,
                'gates': gates,  # (N, K, 2048) softmax后的门控权重，用于entropy正则
                'dominant_domain': dominant_domain,
                'cgea_iter': self._cgea_iter_count,
                'is_warmup': is_warmup,
                'use_k3': use_k3,
            }
            
        else:
            # ============ Inference Mode ============
            # 与META原始代码保持一致的forward顺序
            x_expert1 = self.base(x, ids=1)
            self.get_in_expert_list(1)
            
            x_expert2 = self.base(x, ids=2)
            self.get_in_expert_list(2)
            
            x_expert3 = self.base(x, ids=3)
            self.get_in_expert_list(3)
            
            x_agg = self.base_agg(self.base(x, ids=4))
            
            # Collect BN statistics
            self.get_bn_list()
            
            # Calculate EMD distances for each expert
            EMD_expert1 = self._calculate_emd_distance_training(1)  # (N, 53)
            EMD_expert2 = self._calculate_emd_distance_training(2)
            EMD_expert3 = self._calculate_emd_distance_training(3)
            
            # ⭐ CGEA: 推理时使用与训练一致的通道级门控 ⭐
            # META原始代码推理时用EMD.sum()作标量权重（与训练时affine网络不一致！）
            # CGEA统一训练和推理，使用相同的ChannelGateMLP，消除train-test不一致
            feat_agg = self.gap(x_agg).view(batch_size, -1)
            # 推理时f_agg作为内容信号（与训练一致）
            f_agg_for_gate = feat_agg.detach()
            tau = self.gate_temperature  # fixed at 1.0
            
            gate1 = self.channel_gate_expert1(EMD_expert1, f_agg_for_gate)  # (N, 2048)
            gate2 = self.channel_gate_expert2(EMD_expert2, f_agg_for_gate)  # (N, 2048)
            gate3 = self.channel_gate_expert3(EMD_expert3, f_agg_for_gate)  # (N, 2048)
            # 保持META的聚合顺序: expert2, expert3, expert1
            gates = F.softmax(torch.stack([gate2, gate3, gate1], dim=1) / tau, dim=1)  # (N, 3, 2048)
            
            # 通道级加权聚合 (GAP特征)
            feat_e1 = self.gap(x_expert1).view(batch_size, -1)
            feat_e2 = self.gap(x_expert2).view(batch_size, -1)
            feat_e3 = self.gap(x_expert3).view(batch_size, -1)
            feat_final = gates[:, 0] * feat_e2 + gates[:, 1] * feat_e3 + gates[:, 2] * feat_e1
            # feat_agg 已在上面gate计算前计算
            
            if self.neck == 'bnneck':
                # ⭐⭐⭐ 关键修复：推理时使用专用的 bottleneck_f_final_test ⭐⭐⭐
                # META原始代码在推理时用的是 heads_F_finals（复数s），
                # 而不是训练时用的 heads_F_final
                # 这样可以避免训练时多域轮流训练对BN统计量的"污染"
                feat_final = self.bottleneck_f_final_test(feat_final)
                # ⭐ 使用Aggregation独立的bottleneck BN ⭐
                feat_agg = self.bottleneck_agg(feat_agg)
            
            # Concatenate final and agg features (与META一致)
            # ⭐⭐⭐ 关键修复：推理时总是返回BN后的特征 ⭐⭐⭐
            # META原始代码: embedding_head.py Line 81-83
            #   if targets==None:  # 推理时
            #       return {"features": bn_feat}  # 总是返回BN后！
            # 
            # neck_feat 配置只影响训练时的 loss 计算，不影响推理时的特征
            features = torch.cat((feat_final, feat_agg), dim=-1)
            return features
    
    def _calculate_emd_distance_training(self, expert_id):
        """Calculate EMD distance for training (per-sample, returns (N, 53))
        
        与META原始代码一致：
        for i in range(len(self.bn_mean_Expert2)):
            EMD_ = self.EMD(self.bn_mean_Expert2[i], self.bn_var_Expert2[i],
                           self.in_mean_Expert2[i], self.in_var_Expert2[i])
            if i==0:
                EMD_Expert2 = EMD_
            else:
                EMD_Expert2 = torch.cat((EMD_Expert2, EMD_), dim=-1)
        
        Args:
            expert_id: 1, 2, or 3
        
        Returns:
            EMD distance tensor (N, num_bn_layers) - per-sample, per-layer distance
        """
        if expert_id == 1:
            bn_mean, bn_var = self.bn_mean_expert1, self.bn_var_expert1
            in_mean, in_var = self.in_mean_expert1, self.in_var_expert1
        elif expert_id == 2:
            bn_mean, bn_var = self.bn_mean_expert2, self.bn_var_expert2
            in_mean, in_var = self.in_mean_expert2, self.in_var_expert2
        else:
            bn_mean, bn_var = self.bn_mean_expert3, self.bn_var_expert3
            in_mean, in_var = self.in_mean_expert3, self.in_var_expert3
        
        device = next(self.parameters()).device
        
        if len(bn_mean) == 0 or len(in_mean) == 0:
            # 如果统计量未收集，返回零张量
            # 假设batch_size为64，但实际会在forward时覆盖
            return torch.zeros(64, 53).to(device)
        
        EMD_list = []
        for i in range(len(bn_mean)):
            if i < len(in_mean):
                EMD_ = self.EMD(bn_mean[i], bn_var[i], in_mean[i], in_var[i])  # (N, 1)
                EMD_list.append(EMD_)
        
        if EMD_list:
            return torch.cat(EMD_list, dim=-1)  # (N, num_layers)
        else:
            return torch.zeros(64, len(bn_mean)).to(device)

    def _compute_virtual_emd(self, lambda_mix, expert_id):
        """CDVES: 计算虚拟域EMD距离
        
        通过Dirichlet采样的混合系数插值BN统计量，创建虚拟域分布。
        然后计算虚拟域与指定Expert的IN统计量之间的EMD距离。
        
        Args:
            lambda_mix: (3,) Dirichlet混合系数 [λ_1, λ_2, λ_3]
            expert_id: 1, 2, or 3 — 计算虚拟域与哪个Expert的IN统计量的EMD
            
        Returns:
            virtual_emd: (N, num_layers) — 虚拟域EMD距离向量
        """
        # 3组BN统计量
        bn_means = [self.bn_mean_expert1, self.bn_mean_expert2, self.bn_mean_expert3]
        bn_vars = [self.bn_var_expert1, self.bn_var_expert2, self.bn_var_expert3]
        
        # 选择对应Expert的IN统计量
        if expert_id == 1:
            in_mean, in_var = self.in_mean_expert1, self.in_var_expert1
        elif expert_id == 2:
            in_mean, in_var = self.in_mean_expert2, self.in_var_expert2
        else:
            in_mean, in_var = self.in_mean_expert3, self.in_var_expert3
        
        device = next(self.parameters()).device
        
        # 确保所有统计量都已收集
        num_layers = min(len(bn_means[0]), len(bn_means[1]), len(bn_means[2]), len(in_mean))
        if num_layers == 0:
            return torch.zeros(64, 53).to(device)
        
        EMD_list = []
        for i in range(num_layers):
            # 插值BN统计量: μ_v = Σ λ_k × μ_k, σ²_v = Σ λ_k × σ²_k
            mean_v = (lambda_mix[0] * bn_means[0][i] + 
                      lambda_mix[1] * bn_means[1][i] + 
                      lambda_mix[2] * bn_means[2][i])
            var_v = (lambda_mix[0] * bn_vars[0][i] + 
                     lambda_mix[1] * bn_vars[1][i] + 
                     lambda_mix[2] * bn_vars[2][i])
            
            if i < len(in_mean) and i < len(in_var):
                EMD_ = self.EMD(mean_v, var_v, in_mean[i], in_var[i])
                EMD_list.append(EMD_)
        
        if EMD_list:
            return torch.cat(EMD_list, dim=-1)
        else:
            return torch.zeros(64, 53).to(device)

    def load_param(self, trained_path):
        # robust loading: handle checkpoints that store a dict with 'state_dict',
        # handle 'module.' prefix from DataParallel, skip classifier layers,
        # and avoid KeyError for unexpected/missing keys.
        checkpoint = torch.load(trained_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            param_dict = checkpoint['state_dict']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            param_dict = checkpoint['model']
        else:
            param_dict = checkpoint.state_dict()

        # normalize keys (remove 'module.' if present) and filter out classifier
        new_param = {}
        for k, v in param_dict.items():
            kk = k[7:] if k.startswith('module.') else k
            if 'classifier' in kk:
                continue
            new_param[kk] = v

        own_state = self.state_dict()
        # copy parameters that match
        for k, v in new_param.items():
            if k in own_state:
                try:
                    own_state[k].copy_(v)
                except Exception:
                    print(f"Skipped copying parameter {k}: shape mismatch")
            else:
                print(f"Skipping unexpected key in checkpoint: {k}")

        # report missing keys (for user's info)
        missing = set(own_state.keys()) - set(new_param.keys())
        if missing:
            print(f"Warning: the following keys are missing in the checkpoint and left as initialized ({len(missing)}):\n",
                  ', '.join(list(missing)[:10]) + (', ...' if len(missing) > 10 else ''))

    # ============ META Methods ============
    def init_bn_lists(self):
        """Initialize BN statistics lists for each expert"""
        self.bn_mean_expert1 = []
        self.bn_mean_expert2 = []   
        self.bn_mean_expert3 = []
        self.bn_var_expert1 = []
        self.bn_var_expert2 = []   
        self.bn_var_expert3 = []

    def init_in_lists(self):
        """Initialize Instance Norm statistics lists for each expert"""
        self.in_mean_expert1 = []  
        self.in_var_expert1 = []
        self.in_mean_expert2 = []  
        self.in_var_expert2 = []
        self.in_mean_expert3 = []  
        self.in_var_expert3 = []
    
    def get_bn_list(self):
        """Collect BN running statistics from backbone for EMD calculation"""
        self.init_bn_lists()
        for module_name, value in self.base.state_dict().items():
            if 'downsample' not in module_name:
                # Collect bn11, bn21, bn31 for Expert1
                if ('bn11.running_mean' in module_name or 'bn21.running_mean' in module_name or 
                    'bn31.running_mean' in module_name):
                    self.bn_mean_expert1.append(value)
                elif ('bn11.running_var' in module_name or 'bn21.running_var' in module_name or 
                      'bn31.running_var' in module_name):
                    self.bn_var_expert1.append(value)
                # Collect bn12, bn22, bn32 for Expert2
                elif ('bn12.running_mean' in module_name or 'bn22.running_mean' in module_name or 
                      'bn32.running_mean' in module_name):
                    self.bn_mean_expert2.append(value)
                elif ('bn12.running_var' in module_name or 'bn22.running_var' in module_name or 
                      'bn32.running_var' in module_name):
                    self.bn_var_expert2.append(value)
                # Collect bn13, bn23, bn33 for Expert3
                elif ('bn13.running_mean' in module_name or 'bn23.running_mean' in module_name or 
                      'bn33.running_mean' in module_name):
                    self.bn_mean_expert3.append(value)
                elif ('bn13.running_var' in module_name or 'bn23.running_var' in module_name or 
                      'bn33.running_var' in module_name):
                    self.bn_var_expert3.append(value)
            else:
                # Downsample layers: .2=expert1, .3=expert2, .4=expert3
                if '.2.running_mean' in module_name:
                    self.bn_mean_expert1.append(value)
                elif '.2.running_var' in module_name:
                    self.bn_var_expert1.append(value)
                elif '.3.running_mean' in module_name:
                    self.bn_mean_expert2.append(value)
                elif '.3.running_var' in module_name:
                    self.bn_var_expert2.append(value)
                elif '.4.running_mean' in module_name:
                    self.bn_mean_expert3.append(value)
                elif '.4.running_var' in module_name:
                    self.bn_var_expert3.append(value)
    
    def get_in_expert_list(self, expert_id):
        """Collect Instance Norm statistics for specific expert
        
        修复：直接从IN_cal模块获取属性，而不是从state_dict
        因为IN统计量现在是普通属性而不是registered buffer
        """
        if expert_id == 1:
            self.in_mean_expert1 = []
            self.in_var_expert1 = []
        elif expert_id == 2:
            self.in_mean_expert2 = []
            self.in_var_expert2 = []
        elif expert_id == 3:
            self.in_mean_expert3 = []
            self.in_var_expert3 = []
        
        # 遍历所有IN_cal模块收集统计量
        for name, module in self.base.named_modules():
            if module.__class__.__name__ == 'IN_cal':
                if hasattr(module, 'mean_in') and module.mean_in is not None:
                    if expert_id == 1:
                        self.in_mean_expert1.append(module.mean_in.detach().clone())
                    elif expert_id == 2:
                        self.in_mean_expert2.append(module.mean_in.detach().clone())
                    elif expert_id == 3:
                        self.in_mean_expert3.append(module.mean_in.detach().clone())
                
                if hasattr(module, 'var_in') and module.var_in is not None:
                    if expert_id == 1:
                        self.in_var_expert1.append(module.var_in.detach().clone())
                    elif expert_id == 2:
                        self.in_var_expert2.append(module.var_in.detach().clone())
                    elif expert_id == 3:
                        self.in_var_expert3.append(module.var_in.detach().clone())
    
    def EMD(self, u1, c1_squ, u2, c2_squ):
        """Calculate Earth Mover's Distance between BN statistics and IN statistics
        
        与META原始代码一致：
        def EMD(self, u1, c1_squ, u2, c2_squ):  # u1,c1_squ [C] | u2, c2_squ [N,C]
            u1 = u1.repeat(u2.shape[0], 1)
            c1_squ = c1_squ.repeat(c2_squ.shape[0], 1)
            W = ((u1 - u2).pow(2).sum(dim=-1) + (c1_squ.pow(1/2) - c2_squ.pow(1/2)).pow(2).sum(dim=-1)).pow(1/2)
            return W.unsqueeze(-1)
        
        Args:
            u1, c1_squ: mean and variance of expert's BN running statistics (shape: (C,))
            u2, c2_squ: mean and variance of current batch's IN statistics (shape: (N, C))
        
        Returns:
            EMD distance tensor (shape: (N, 1)) - per-sample distance to this expert
        """
        device = u1.device if isinstance(u1, torch.Tensor) else next(self.parameters()).device
        
        u1 = u1.to(device)
        u2 = u2.to(device)
        c1_squ = c1_squ.to(device)
        c2_squ = c2_squ.to(device)
        
        # 确保形状正确
        # BN统计量: (C,) -> 扩展到 (N, C)
        # IN统计量: (N, C)
        if u2.dim() == 1:
            # 如果IN统计量意外地是1D (旧的错误情况)，按旧逻辑处理
            W = ((u1 - u2).pow(2).sum() + 
                 (c1_squ.pow(0.5) - c2_squ.pow(0.5)).pow(2).sum()).pow(0.5)
            return W.unsqueeze(0)  # Shape: (1,)
        
        # 正确的META实现：
        # 扩展BN统计量以匹配batch size
        N = u2.shape[0]
        u1_expanded = u1.unsqueeze(0).expand(N, -1)  # (C,) -> (N, C)
        c1_expanded = c1_squ.unsqueeze(0).expand(N, -1)  # (C,) -> (N, C)
        
        # 计算Wasserstein距离 (EMD for Gaussian distributions)
        # W_2 = sqrt(||mu1-mu2||^2 + ||sigma1 - sigma2||^2)
        # 这里sigma = sqrt(variance)
        W = ((u1_expanded - u2).pow(2).sum(dim=-1) + 
             (c1_expanded.pow(0.5) - c2_squ.pow(0.5)).pow(2).sum(dim=-1)).pow(0.5)
        
        return W.unsqueeze(-1)  # Shape: (N, 1)
    
    def get_pair(self, features, targets):
        """Get anchor-positive and anchor-negative distances for metric loss
        
        Args:
            features: feature embeddings (N, D)
            targets: person IDs (N,)
        
        Returns:
            dist_ap: anchor-positive distances
            dist_an: anchor-negative distances
        """
        n = features.size(0)
        
        # Compute pairwise distance matrix
        dist = torch.pow(features, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(features, features.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
        
        # For each anchor, find the hardest positive and negative
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        
        for i in range(n):
            # Hardest positive
            dist_ap.append(dist[i][mask[i]].max().unsqueeze(0))
            # Hardest negative  
            dist_an.append(dist[i][mask[i] == 0].min().unsqueeze(0))
        
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        
        return dist_ap, dist_an
    
    def metricloss(self, dist_oral_ap, dist_oral_an, dist_combine_ap, dist_combine_an):
        """Metric loss to preserve distance relationships after aggregation
        
        Ensures aggregated features maintain expert's metric space structure:
        - Aggregated AP distance should be closer than expert AP
        - Aggregated AN distance should be farther than expert AN
        """
        y = dist_oral_ap.new_ones(dist_oral_ap.size())
        ap_loss = self.ranking_loss(dist_oral_ap, dist_combine_ap, y)
        an_loss = self.ranking_loss(dist_combine_an, dist_oral_an, y)
        return ap_loss + an_loss
    
    def _set_expert_bn_mode(self, dominant_domain):
        """Set BN layers train/eval mode based on current domain
        
        与META原始代码完全一致的BN模式管理:
        - 只管理Expert 1, 2, 3的BN
        - Expert 4 (Aggregation)的BN始终保持默认状态(训练模式)
        - 当前域的Expert BN: train mode + requires_grad=True
        - 其他域的Expert BN: eval mode + requires_grad=False
        
        META原始代码位置: META/fastreid/engine/train_loop.py
        
        Args:
            dominant_domain: 0 for Expert1, 1 for Expert2, 2 for Expert3
        """
        # 首先把Expert 1, 2, 3的BN都设为eval mode (冻结)
        for expert_id in [1, 2, 3]:
            self._set_bn_eval(expert_id)
        
        # 然后只把当前expert的BN设为train mode
        current_expert = dominant_domain + 1  # domain 0 -> expert 1, etc.
        self._set_bn_train(current_expert)
        
        # 注意: Expert 4 (bn14, bn24, bn34, downsample.5) 用于Aggregation
        # 不在这里管理，始终保持训练状态（与META原始代码一致）
    
    def _set_bn_train(self, expert_id):
        """Set specific expert's BN layers to train mode
        
        与META原始代码完全一致:
        1. 设置module.train()
        2. 设置requires_grad_(True)
        
        覆盖的BN层:
        - bn1{expert_id}: 初始conv后的BN和Bottleneck中第一个BN
        - bn2{expert_id}: Bottleneck中第二个BN  
        - bn3{expert_id}: Bottleneck中第三个BN
        - downsample[{expert_id+1}]: downsample中的BN
        
        Args:
            expert_id: 1 for Expert1, 2 for Expert2, 3 for Expert3
        """
        # BN命名规则：bn{position}{expert_id}
        # 与META原始代码匹配模式一致
        bn_suffixes = [f'bn1{expert_id}', f'bn2{expert_id}', f'bn3{expert_id}']
        
        # downsample BN索引: expert1->2, expert2->3, expert3->4
        downsample_idx = expert_id + 1
        
        for name, module in self.base.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                last_name = name.split('.')[-1]
                
                # 匹配Bottleneck中的BN和初始层的BN
                if last_name in bn_suffixes:
                    module.train()
                    for p in module.parameters():
                        p.requires_grad_(True)
                    continue
                
                # 匹配downsample中的BN
                # META原始代码: module[2].train() for Expert1
                if 'downsample' in name and last_name == str(downsample_idx):
                    module.train()
                    for p in module.parameters():
                        p.requires_grad_(True)
    
    def _set_bn_eval(self, expert_id):
        """Set specific expert's BN layers to eval mode (freeze statistics and parameters)
        
        与META原始代码完全一致:
        1. 设置module.eval()  
        2. 设置requires_grad_(False) - 冻结gamma和beta参数
        
        Args:
            expert_id: 1 for Expert1, 2 for Expert2, 3 for Expert3
        """
        bn_suffixes = [f'bn1{expert_id}', f'bn2{expert_id}', f'bn3{expert_id}']
        downsample_idx = expert_id + 1
        
        for name, module in self.base.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                last_name = name.split('.')[-1]
                
                # 匹配Bottleneck中的BN
                if last_name in bn_suffixes:
                    module.eval()
                    for p in module.parameters():
                        p.requires_grad_(False)
                    continue
                
                # 匹配downsample中的BN
                if 'downsample' in name and last_name == str(downsample_idx):
                    module.eval()
                    for p in module.parameters():
                        p.requires_grad_(False)
