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


class Baseline(nn.Module):
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat, model_name, pretrain_choice, num_domains=2, num_experts=3, domain_num_classes=None):
        super(Baseline, self).__init__()
        
        # 存僨expert数量
        self.num_experts = num_experts
        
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
        
        # ===== Dual-signal aggregation gate networks =====
        # 输入: cat(f_anchor, f_other, emd_other)
        #   - f_anchor + f_other: 2*D 维，衡量表征空间对齐度（语义相似性）
        #   - emd_other:   53 维，每BN层一个Wasserstein距离，衡量分布空间对齐度（风格相似性）
        # 两路信号互补，gate网络自适应学习如何融合
        gate_hidden = 256
        gate_in = self.in_planes * 2 + 53  # 2*2048 + 53 = 4149
        self.gate_expert1 = nn.Sequential(
            nn.Linear(gate_in, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 1),
        )
        self.gate_expert2 = nn.Sequential(
            nn.Linear(gate_in, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 1),
        )
        self.gate_expert3 = nn.Sequential(
            nn.Linear(gate_in, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 1),
        )
        for gate in [self.gate_expert1, self.gate_expert2, self.gate_expert3]:
            nn.init.kaiming_normal_(gate[0].weight, mode='fan_out')
            nn.init.constant_(gate[0].bias, 0)
            nn.init.kaiming_normal_(gate[2].weight, mode='fan_out')
            nn.init.constant_(gate[2].bias, 0)
        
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
            # 对非当前Expert使用torch.no_grad节省内存
            
            if dominant_domain == 0:
                x_expert1 = self.base(x, ids=1)
                self.get_in_expert_list(1)
                
                with torch.no_grad():
                    x_expert2 = self.base(x, ids=2)
                    self.get_in_expert_list(2)
                    x_expert3 = self.base(x, ids=3)
                    self.get_in_expert_list(3)
                
                x_current_expert = x_expert1
                expert_id = 1
                
            elif dominant_domain == 1:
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
            
            # ============ Step 6: Calculate F_final (知识蒸馏特征) ============
            # F_final是其他2个Experts的加权聚合
            # 权重由特征空间门控网络决定：gate(cat(f_anchor, f_other))
            # f_anchor = 当前Expert的GAP特征；f_other = 候选Expert的GAP特征
            # GAP特征不经过BN（保留原始分布信息），且对候选Expert用detach
            
            # gate 输入: cat(f_anchor, f_other, emd_other)
            # emd_other: (N, 53)，当前样本在该Expert分布空间下的每层Wasserstein距离
            f_anchor = self.gap(x_current_expert).view(batch_size, -1).detach()
            
            if dominant_domain == 0:
                # 聚合Expert2和Expert3
                f2 = self.gap(x_expert2).view(batch_size, -1).detach()
                f3 = self.gap(x_expert3).view(batch_size, -1).detach()
                emd2 = self._calculate_emd_distance_training(2)  # (N, 53)
                emd3 = self._calculate_emd_distance_training(3)
                
                logit2 = self.gate_expert2(torch.cat([f_anchor, f2, emd2], dim=-1))  # (N, 1)
                logit3 = self.gate_expert3(torch.cat([f_anchor, f3, emd3], dim=-1))  # (N, 1)
                aff = F.softmax(torch.cat([logit2, logit3], dim=-1), dim=-1)          # (N, 2)
                
                x_final = aff[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert2.detach() + \
                          aff[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert3.detach()
                
            elif dominant_domain == 1:
                # 聚合Expert1和Expert3
                f1 = self.gap(x_expert1).view(batch_size, -1).detach()
                f3 = self.gap(x_expert3).view(batch_size, -1).detach()
                emd1 = self._calculate_emd_distance_training(1)
                emd3 = self._calculate_emd_distance_training(3)
                
                logit1 = self.gate_expert1(torch.cat([f_anchor, f1, emd1], dim=-1))
                logit3 = self.gate_expert3(torch.cat([f_anchor, f3, emd3], dim=-1))
                aff = F.softmax(torch.cat([logit1, logit3], dim=-1), dim=-1)
                
                x_final = aff[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert1.detach() + \
                          aff[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert3.detach()
                
            else:  # dominant_domain == 2
                # 聚合Expert1和Expert2
                f1 = self.gap(x_expert1).view(batch_size, -1).detach()
                f2 = self.gap(x_expert2).view(batch_size, -1).detach()
                emd1 = self._calculate_emd_distance_training(1)
                emd2 = self._calculate_emd_distance_training(2)
                
                logit1 = self.gate_expert1(torch.cat([f_anchor, f1, emd1], dim=-1))
                logit2 = self.gate_expert2(torch.cat([f_anchor, f2, emd2], dim=-1))
                aff = F.softmax(torch.cat([logit1, logit2], dim=-1), dim=-1)
                
                x_final = aff[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert1.detach() + \
                          aff[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert2.detach()
            

            # F_final features (用于知识蒸馏loss)
            # ⭐ 重要：feat_final_before_bn用于metric loss (与META原始NECK_FEAT:before一致)
            feat_final_before_bn = self.gap(x_final).view(batch_size, -1)
            if self.neck == 'bnneck':
                # ⭐ 使用F_final独立的bottleneck BN ⭐
                feat_final = self.bottleneck_f_final(feat_final_before_bn)
            else:
                feat_final = feat_final_before_bn
            # F_final的分类使用aggregation的classifier (global IDs)
            score_final = self.classifier(feat_final)
            
            # ============ Step 7: Aggregation network ============
            x_agg = self.base_agg(self.base(x, ids=4))
            # ⭐ 保存BN前的特征用于triplet loss
            feat_agg_before_bn = self.gap(x_agg).view(batch_size, -1)
            if self.neck == 'bnneck':
                # ⭐ 使用Aggregation独立的bottleneck BN ⭐
                feat_agg = self.bottleneck_agg(feat_agg_before_bn)
            else:
                feat_agg = feat_agg_before_bn
            score_agg = self.classifier(feat_agg)
            
            # ============ Step 8: Return ============
            # ⭐⭐⭐ 关键修复：返回BN前的特征用于triplet loss ⭐⭐⭐
            # META原始配置: NECK_FEAT: before
            # 意味着triplet loss应该使用BN前的特征
            return {
                'score_expert': score_expert,
                'score_final': score_final,
                'score_agg': score_agg,
                'feat_expert': feat_expert,              # BN后，用于分类loss
                'feat_final': feat_final,                # BN后，用于分类
                'feat_agg': feat_agg,                    # BN后，用于分类loss
                'feat_expert_before_bn': feat_expert_before_bn,  # BN前，用于triplet loss和metric loss
                'feat_final_before_bn': feat_final_before_bn,    # BN前，用于metric loss
                'feat_agg_before_bn': feat_agg_before_bn,        # BN前，用于triplet loss
                'dominant_domain': dominant_domain,
                # 'loss_cos_adv': loss_cos_adv,            # BN参数余弦距离对抗损失
            }
            
        else:
            # ============ Inference Mode ============
            x_expert1 = self.base(x, ids=1)
            self.get_in_expert_list(1)
            x_expert2 = self.base(x, ids=2)
            self.get_in_expert_list(2)
            x_expert3 = self.base(x, ids=3)
            self.get_in_expert_list(3)
            x_agg = self.base_agg(self.base(x, ids=4))
            
            # 收集BN统计量，计算每个Expert的EMD (N, 53)
            self.get_bn_list()
            emd1 = self._calculate_emd_distance_training(1)
            emd2 = self._calculate_emd_distance_training(2)
            emd3 = self._calculate_emd_distance_training(3)
            
            # ============ 双信号 gate consensus 聚合 (推理) ============
            # consensus score(i) = gate_j(fi, fj, emd_j) + gate_k(fi, fk, emd_k)
            # 特征对衡量表征对齐，EMD衡量分布对齐，gate自适应融合两路信号
            f1 = self.gap(x_expert1).view(batch_size, -1)
            f2 = self.gap(x_expert2).view(batch_size, -1)
            f3 = self.gap(x_expert3).view(batch_size, -1)
            
            # Expert1 的 consensus
            s1 = self.gate_expert2(torch.cat([f1, f2, emd2], dim=-1)) + \
                 self.gate_expert3(torch.cat([f1, f3, emd3], dim=-1))  # (N, 1)
            # Expert2 的 consensus
            s2 = self.gate_expert1(torch.cat([f2, f1, emd1], dim=-1)) + \
                 self.gate_expert3(torch.cat([f2, f3, emd3], dim=-1))  # (N, 1)
            # Expert3 的 consensus
            s3 = self.gate_expert1(torch.cat([f3, f1, emd1], dim=-1)) + \
                 self.gate_expert2(torch.cat([f3, f2, emd2], dim=-1))  # (N, 1)
            
            aff = F.softmax(torch.cat([s1, s2, s3], dim=-1), dim=-1)  # (N, 3)
            
            x_final = aff[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert1 + \
                      aff[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert2 + \
                      aff[:, 2].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert3
            
            # Extract features
            feat_final = self.gap(x_final).view(batch_size, -1)
            feat_agg = self.gap(x_agg).view(batch_size, -1)
            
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
    
    # ============ TT-AFC Methods: Test-Time Adaptive Feature Calibration ============
    
    def save_original_bn_stats(self):
        """Deep copy all Expert BN layers' running_mean/running_var for later restoration.
        Call this BEFORE calibrate_bn_with_gallery().
        """
        self._original_bn_stats = {}
        for name, module in self.base.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                last_name = name.split('.')[-1]
                is_expert_bn = False
                for eid in [1, 2, 3]:
                    suffixes = [f'bn1{eid}', f'bn2{eid}', f'bn3{eid}']
                    ds_idx = eid + 1
                    if last_name in suffixes:
                        is_expert_bn = True
                        break
                    if 'downsample' in name and last_name == str(ds_idx):
                        is_expert_bn = True
                        break
                if is_expert_bn:
                    self._original_bn_stats[f"base::{name}"] = {
                        'running_mean': module.running_mean.clone(),
                        'running_var': module.running_var.clone(),
                    }

        # Also save Global branch BN stats (base_agg layer3 BNs).
        if hasattr(self, 'base_agg'):
            for name, module in self.base_agg.named_modules():
                if isinstance(module, nn.BatchNorm2d):
                    self._original_bn_stats[f"base_agg::{name}"] = {
                        'running_mean': module.running_mean.clone(),
                        'running_var': module.running_var.clone(),
                    }
    
    def restore_original_bn_stats(self):
        """Restore all Expert BN stats from the saved copy."""
        if not hasattr(self, '_original_bn_stats') or not self._original_bn_stats:
            return
        for name, module in self.base.named_modules():
            key = f"base::{name}"
            if key in self._original_bn_stats:
                module.running_mean.copy_(self._original_bn_stats[key]['running_mean'])
                module.running_var.copy_(self._original_bn_stats[key]['running_var'])

        if hasattr(self, 'base_agg'):
            for name, module in self.base_agg.named_modules():
                key = f"base_agg::{name}"
                if key in self._original_bn_stats:
                    module.running_mean.copy_(self._original_bn_stats[key]['running_mean'])
                    module.running_var.copy_(self._original_bn_stats[key]['running_var'])

        self._original_bn_stats = {}
    
    def _get_bn_modules_by_expert(self):
        """Return dict: expert_id -> list of (name, bn_module).
        Layer ordering matches get_bn_list() — state_dict traversal order,
        where downsample BN is interleaved right after bn3{k} in each block.
        
        Single-pass iteration over named_modules to preserve correct ordering.
        """
        expert_bns = {1: [], 2: [], 3: []}
        
        for name, module in self.base.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                last_name = name.split('.')[-1]
                for eid in [1, 2, 3]:
                    suffixes = [f'bn1{eid}', f'bn2{eid}', f'bn3{eid}']
                    ds_idx = eid + 1
                    if 'downsample' not in name and last_name in suffixes:
                        expert_bns[eid].append((name, module))
                        break
                    elif 'downsample' in name and last_name == str(ds_idx):
                        expert_bns[eid].append((name, module))
                        break
        
        return expert_bns

    def _get_agg_bn_modules(self):
        """Return ordered list of (name, bn_module) for base_agg BN layers."""
        agg_bns = []
        if not hasattr(self, 'base_agg'):
            return agg_bns

        for name, module in self.base_agg.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                agg_bns.append((name, module))

        return agg_bns
    
    def calibrate_bn_with_gallery(self, gallery_in_means, gallery_in_vars, beta,
                                  gallery_agg_means=None, gallery_agg_vars=None):
        """Gallery-Aware BN Calibration (TT-AFC Step 1).
        
        Per-channel adaptive calibration for each Expert k, layer l, channel c:
            alpha_c = exp(-beta * |mu_k^bn(l,c) - mu_gallery^in(l,c)|)
            hat_mu_c = alpha_c * mu_bn_c + (1 - alpha_c) * mu_gallery_c
            hat_var_c = alpha_c * var_bn_c + (1 - alpha_c) * var_gallery_c
        
        Per-channel granularity avoids the dimension-scaling issue of L2 norm:
        channels close to gallery stay unchanged, distant channels shift.
        
        Args:
            gallery_in_means: list of L tensors, each (C_l,) — gallery average IN mean per layer
            gallery_in_vars:  list of L tensors, each (C_l,) — gallery average IN var per layer
            beta: float — calibration sensitivity
            gallery_agg_means: optional list of M tensors, each (C_m,) for base_agg BN-input means
            gallery_agg_vars:  optional list of M tensors, each (C_m,) for base_agg BN-input vars
        """
        expert_bns = self._get_bn_modules_by_expert()
        agg_bns = self._get_agg_bn_modules()
        
        total_calibrated = 0
        alpha_stats = []  # for logging
        
        for eid in [1, 2, 3]:
            bn_modules = expert_bns[eid]
            for layer_idx, (bn_name, bn_module) in enumerate(bn_modules):
                if layer_idx >= len(gallery_in_means):
                    break
                
                mu_bn = bn_module.running_mean
                var_bn = bn_module.running_var
                mu_gal = gallery_in_means[layer_idx].to(mu_bn.device)
                var_gal = gallery_in_vars[layer_idx].to(var_bn.device)
                
                # Per-channel adaptive blending
                # d_c small -> alpha_c~1 (keep BN), d_c large -> alpha_c~0 (use gallery)
                d_c = (mu_bn - mu_gal).abs()  # (C,)
                alpha_c = torch.exp(-beta * d_c)  # (C,)
                
                bn_module.running_mean.copy_(alpha_c * mu_bn + (1 - alpha_c) * mu_gal)
                bn_module.running_var.copy_(alpha_c * var_bn + (1 - alpha_c) * var_gal)
                
                alpha_stats.append(alpha_c.mean().item())
                total_calibrated += 1

        # Calibrate Global branch BNs (base_agg) with gallery BN-input statistics.
        if gallery_agg_means is not None and gallery_agg_vars is not None:
            for layer_idx, (bn_name, bn_module) in enumerate(agg_bns):
                if layer_idx >= len(gallery_agg_means):
                    break

                mu_bn = bn_module.running_mean
                var_bn = bn_module.running_var
                mu_gal = gallery_agg_means[layer_idx].to(mu_bn.device)
                var_gal = gallery_agg_vars[layer_idx].to(var_bn.device)

                d_c = (mu_bn - mu_gal).abs()
                alpha_c = torch.exp(-beta * d_c)

                bn_module.running_mean.copy_(alpha_c * mu_bn + (1 - alpha_c) * mu_gal)
                bn_module.running_var.copy_(alpha_c * var_bn + (1 - alpha_c) * var_gal)

                alpha_stats.append(alpha_c.mean().item())
                total_calibrated += 1
        
        if alpha_stats:
            import logging
            logger = logging.getLogger("reid_baseline.inference_ttafc")
            avg_alpha = sum(alpha_stats) / len(alpha_stats)
            min_alpha = min(alpha_stats)
            max_alpha = max(alpha_stats)
            logger.info(f"BN calibration stats: {total_calibrated} layers, "
                        f"avg_alpha={avg_alpha:.4f}, min={min_alpha:.4f}, max={max_alpha:.4f}")

    def forward_collect_gallery_agg_bn_stats(self, x):
        """Collect per-layer BN-input statistics for Global branch (base_agg) on gallery batch.

        Returns:
            means_list, vars_list
            Each entry has shape (N, C) for one BN layer in base_agg.
        """
        if not hasattr(self, 'base_agg'):
            return [], []

        x = (x - self.pixel_mean) / self.pixel_std
        means_list = []
        vars_list = []
        hooks = []

        def _make_hook():
            def _hook(module, inputs, outputs):
                feat = inputs[0]
                means_list.append(feat.mean(dim=(2, 3)).detach().clone())
                vars_list.append(feat.var(dim=(2, 3), unbiased=False).detach().clone())
            return _hook

        for _, bn_module in self._get_agg_bn_modules():
            hooks.append(bn_module.register_forward_hook(_make_hook()))

        with torch.no_grad():
            x_base = self.base(x, ids=4)
            _ = self.base_agg(x_base)

        for h in hooks:
            h.remove()

        return means_list, vars_list
    
    def forward_collect_gallery_in_stats(self, x):
        """Run all 3 experts to collect IN_cal statistics for a gallery batch.
        
        Returns:
            dict {expert_id: (means_list, vars_list)}
            Each means_list has L entries of shape (N, C_l).
        """
        x = (x - self.pixel_mean) / self.pixel_std
        with torch.no_grad():
            for eid in [1, 2, 3]:
                _ = self.base(x, ids=eid)
                self.get_in_expert_list(eid)
        
        result = {}
        for eid in [1, 2, 3]:
            if eid == 1:
                result[eid] = (list(self.in_mean_expert1), list(self.in_var_expert1))
            elif eid == 2:
                result[eid] = (list(self.in_mean_expert2), list(self.in_var_expert2))
            else:
                result[eid] = (list(self.in_mean_expert3), list(self.in_var_expert3))
        return result
    
    def forward_with_emd_storage(self, x):
        """Inference forward that also returns per-expert features and EMD vectors.
        
        Returns dict:
            'features':     (N, 4096) — standard cat(feat_final, feat_agg)
            'expert_feats': (N, 3, 2048) — per-expert GAP features (before BN)
            'emd_vectors':  (N, 3, L) — per-expert EMD distance vectors
            'feat_agg':     (N, 2048) — aggregation features (after BN)
        """
        x = (x - self.pixel_mean) / self.pixel_std
        batch_size = x.size(0)
        
        x_expert1 = self.base(x, ids=1)
        self.get_in_expert_list(1)
        x_expert2 = self.base(x, ids=2)
        self.get_in_expert_list(2)
        x_expert3 = self.base(x, ids=3)
        self.get_in_expert_list(3)
        
        x_agg = self.base_agg(self.base(x, ids=4))
        self.get_bn_list()
        
        EMD_expert1 = self._calculate_emd_distance_training(1)
        EMD_expert2 = self._calculate_emd_distance_training(2)
        EMD_expert3 = self._calculate_emd_distance_training(3)
        
        # Per-expert GAP features (before bottleneck BN)
        feat_e1 = self.gap(x_expert1).view(batch_size, -1)
        feat_e2 = self.gap(x_expert2).view(batch_size, -1)
        feat_e3 = self.gap(x_expert3).view(batch_size, -1)
        
        # 双信号 gate consensus 聚合（与 forward() 推理模式一致）
        s1 = self.gate_expert2(torch.cat([feat_e1, feat_e2, EMD_expert2], dim=-1)) + \
             self.gate_expert3(torch.cat([feat_e1, feat_e3, EMD_expert3], dim=-1))
        s2 = self.gate_expert1(torch.cat([feat_e2, feat_e1, EMD_expert1], dim=-1)) + \
             self.gate_expert3(torch.cat([feat_e2, feat_e3, EMD_expert3], dim=-1))
        s3 = self.gate_expert1(torch.cat([feat_e3, feat_e1, EMD_expert1], dim=-1)) + \
             self.gate_expert2(torch.cat([feat_e3, feat_e2, EMD_expert2], dim=-1))
        aff = F.softmax(torch.cat([s1, s2, s3], dim=-1), dim=-1)  # (N, 3)
        
        x_final = aff[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert1 + \
                  aff[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert2 + \
                  aff[:, 2].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert3
        
        feat_final = self.gap(x_final).view(batch_size, -1)
        feat_agg = self.gap(x_agg).view(batch_size, -1)
        
        if self.neck == 'bnneck':
            feat_final = self.bottleneck_f_final_test(feat_final)
            feat_agg = self.bottleneck_agg(feat_agg)
        
        features = torch.cat((feat_final, feat_agg), dim=-1)
        
        expert_feats = torch.stack([feat_e1, feat_e2, feat_e3], dim=1)  # (N, 3, 2048)
        emd_vectors = torch.stack([EMD_expert1, EMD_expert2, EMD_expert3], dim=1)  # (N, 3, L)
        
        return {
            'features': features,
            'expert_feats': expert_feats,
            'emd_vectors': emd_vectors,
            'feat_agg': feat_agg,
        }
    
    def refine_query_features(self, expert_feats, neighbor_emd_avg, feat_agg):
        """Neighbor-Consistent Expert Weight Refinement (TT-AFC Step 2).
        
        Re-computes expert aggregation weights using neighbor-averaged EMD vectors
        instead of noisy single-sample EMD, then re-aggregates expert features.
        
        Args:
            expert_feats:     (Q, 3, 2048) — per-expert GAP features
                              dim1: 0=Expert1, 1=Expert2, 2=Expert3
            neighbor_emd_avg: (Q, 3, L) — neighbor-averaged EMD vectors
                              dim1: 0=Expert1, 1=Expert2, 2=Expert3
            feat_agg:         (Q, 2048) — aggregation features (already BN'd)
        
        Returns:
            refined_features: (Q, 4096) — refined cat(feat_final_refined, feat_agg)
        """
        # META inference order: n1=Expert2, n2=Expert3, n3=Expert1
        emd_e1 = neighbor_emd_avg[:, 0, :]  # (Q, L) Expert1
        emd_e2 = neighbor_emd_avg[:, 1, :]  # (Q, L) Expert2
        emd_e3 = neighbor_emd_avg[:, 2, :]  # (Q, L) Expert3
        
        n1 = emd_e2.sum(-1, keepdim=True)  # Expert2
        n2 = emd_e3.sum(-1, keepdim=True)  # Expert3
        n3 = emd_e1.sum(-1, keepdim=True)  # Expert1
        aff = F.softmax(torch.cat((n1, n2, n3), dim=-1), dim=-1)  # (Q, 3)
        
        # aff[:,0] -> Expert2, aff[:,1] -> Expert3, aff[:,2] -> Expert1
        feat_e1 = expert_feats[:, 0, :]
        feat_e2 = expert_feats[:, 1, :]
        feat_e3 = expert_feats[:, 2, :]
        
        feat_final = aff[:, 0].unsqueeze(-1) * feat_e2 + \
                     aff[:, 1].unsqueeze(-1) * feat_e3 + \
                     aff[:, 2].unsqueeze(-1) * feat_e1  # (Q, 2048)
        
        if self.neck == 'bnneck':
            feat_final = self.bottleneck_f_final_test(feat_final)
        
        return torch.cat((feat_final, feat_agg), dim=-1)  # (Q, 4096)
    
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
