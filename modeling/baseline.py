# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch
from torch import nn
import torch.nn.functional as F

from .backbones.resnet import ResNet, BasicBlock, Bottleneck, ResNet_agg, Bottleneck_agg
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
            print('Loading pretrained ImageNet model......')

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
        
        self.classifier_expert1 = nn.Linear(self.in_planes, num_classes_expert1, bias=False) if self.neck == 'bnneck' else nn.Linear(self.in_planes, num_classes_expert1)
        self.classifier_expert2 = nn.Linear(self.in_planes, num_classes_expert2, bias=False) if self.neck == 'bnneck' else nn.Linear(self.in_planes, num_classes_expert2)
        self.classifier_expert3 = nn.Linear(self.in_planes, num_classes_expert3, bias=False) if self.neck == 'bnneck' else nn.Linear(self.in_planes, num_classes_expert3)
        
        # Apply initialization
        self.classifier_expert1.apply(weights_init_classifier)
        self.classifier_expert2.apply(weights_init_classifier)
        self.classifier_expert3.apply(weights_init_classifier)
        
        # Adaptive aggregation networks (EMD-based weight prediction)
        # 53 = number of BN layers in ResNet50
        self.affine1_expert1 = nn.Linear(53, 512)
        self.affine2_expert1 = nn.Linear(512, 1)
        self.affine1_expert2 = nn.Linear(53, 512)
        self.affine2_expert2 = nn.Linear(512, 1)
        self.affine1_expert3 = nn.Linear(53, 512)
        self.affine2_expert3 = nn.Linear(512, 1)
        
        # Initialize aggregation networks
        nn.init.kaiming_normal_(self.affine1_expert1.weight, mode='fan_out')
        nn.init.constant_(self.affine1_expert1.bias, 0)
        nn.init.kaiming_normal_(self.affine2_expert1.weight, mode='fan_out')
        nn.init.constant_(self.affine2_expert1.bias, 0)
        
        nn.init.kaiming_normal_(self.affine1_expert2.weight, mode='fan_out')
        nn.init.constant_(self.affine1_expert2.bias, 0)
        nn.init.kaiming_normal_(self.affine2_expert2.weight, mode='fan_out')
        nn.init.constant_(self.affine2_expert2.bias, 0)
        
        nn.init.kaiming_normal_(self.affine1_expert3.weight, mode='fan_out')
        nn.init.constant_(self.affine1_expert3.bias, 0)
        nn.init.kaiming_normal_(self.affine2_expert3.weight, mode='fan_out')
        nn.init.constant_(self.affine2_expert3.bias, 0)
        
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
        
        Training mode:
            - Extract features from 3 experts (ids=1,2,3)
            - Extract features from aggregation network (ids=4)
            - Based on domain_label, train corresponding expert
            - Use other experts for knowledge mimic (F_final)
            - Return expert_output, F_final_output, agg_output for loss calculation
        
        Inference mode:
            - Extract features from all experts
            - Calculate adaptive weights based on EMD
            - Return aggregated features
        """
        
        # Normalize input
        x = (x - self.pixel_mean) / self.pixel_std
        
        if self.training:
            # ============ Step 1: Determine which expert to train ============
            # Get dominant domain in this batch (each batch should be single-domain)
            if domain_label is not None and domain_label.numel() > 0:
                dominant_domain = int(torch.mode(domain_label)[0].item())
            else:
                dominant_domain = 0  # Default to Expert1
            
            # ============ Step 1.5: Set BN modes (KEY MECHANISM from META paper) ============
            # Only current expert's BN is in train mode, others are in eval mode
            # This ensures each expert learns domain-specific normalization without contamination
            self._set_expert_bn_mode(dominant_domain)
            
            # ============ Step 2: Forward ONLY current expert (MEMORY OPTIMIZATION) ============
            # KEY INSIGHT: We don't need to forward all experts!
            # - Only forward the current domain's expert
            # - Use saved BN statistics from other experts for EMD calculation
            # - This reduces memory from 5x ResNet50 to 2x ResNet50
            
            if dominant_domain == 0:
                # Train Expert1
                x_expert = self.base(x, ids=1)
                
                # GAP + Bottleneck
                feat_expert = self.gap(x_expert).view(x_expert.size(0), -1)
                if self.neck == 'bnneck':
                    feat_expert = self.bottleneck(feat_expert)
                feat_expert_cls = self.feature_dropout(feat_expert)
                score_expert = self.classifier_expert1(feat_expert_cls)
                
                # Skip F_final and EMD computation to save memory
                # F_final will be re-enabled after fixing memory issues
                
            elif dominant_domain == 1:
                # Train Expert2
                x_expert = self.base(x, ids=2)
                
                feat_expert = self.gap(x_expert).view(x_expert.size(0), -1)
                if self.neck == 'bnneck':
                    feat_expert = self.bottleneck(feat_expert)
                feat_expert_cls = self.feature_dropout(feat_expert)
                score_expert = self.classifier_expert2(feat_expert_cls)
                
            else:  # dominant_domain == 2
                # Train Expert3
                x_expert = self.base(x, ids=3)
                
                feat_expert = self.gap(x_expert).view(x_expert.size(0), -1)
                if self.neck == 'bnneck':
                    feat_expert = self.bottleneck(feat_expert)
                feat_expert_cls = self.feature_dropout(feat_expert)
                score_expert = self.classifier_expert3(feat_expert_cls)
            
            # ============ Step 3: Aggregation network ============
            # TEMPORARY FIX: Skip aggregation during training to save memory
            # TODO: Re-enable after fixing memory issues
            feat_agg = None
            score_agg = None
            
            # ============ Step 4: Return format for loss calculation ============
            # Return None for aggregation outputs (memory optimization)
            return {
                'score_expert': score_expert,
                'score_final': None,  # Not computed to save memory
                'score_agg': None,    # DISABLED: Not computed to save memory
                'feat_expert': feat_expert,
                'feat_final': None,   # Not computed to save memory
                'feat_agg': None,     # DISABLED: Not computed to save memory
                'dominant_domain': dominant_domain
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
            
            # Collect BN statistics
            self.get_bn_list()
            
            # Calculate EMD distances
            EMD_expert1 = self._calculate_emd_distance(1)
            EMD_expert2 = self._calculate_emd_distance(2)
            EMD_expert3 = self._calculate_emd_distance(3)
            
            # Calculate aggregation weights using EMD distances
            # Lower EMD = higher similarity = higher weight
            n1 = (-EMD_expert1.sum()).unsqueeze(0)  # Negative for inverse relationship
            n2 = (-EMD_expert2.sum()).unsqueeze(0)
            n3 = (-EMD_expert3.sum()).unsqueeze(0)
            weights_scalar = F.softmax(torch.cat((n1, n2, n3), dim=-1), dim=-1)  # (3,)
            
            # Expand to batch size
            batch_size = x_expert1.size(0)
            aff = weights_scalar.unsqueeze(0).expand(batch_size, -1)  # (batch_size, 3)
            
            # Aggregate expert features
            x_final = aff[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert1 + \
                      aff[:, 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert2 + \
                      aff[:, 2].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * x_expert3
            
            # Extract features
            feat_final = self.gap(x_final).view(x_final.size(0), -1)
            feat_agg = self.gap(x_agg).view(x_agg.size(0), -1)
            
            if self.neck == 'bnneck':
                feat_final = self.bottleneck(feat_final)
                feat_agg = self.bottleneck(feat_agg)
            
            # Concatenate final and agg features
            features = torch.cat((feat_final, feat_agg), dim=-1)
            
            if self.neck_feat == 'after':
                return features
            else:
                # Return features before BN
                feat_final_raw = self.gap(x_final).view(x_final.size(0), -1)
                feat_agg_raw = self.gap(x_agg).view(x_agg.size(0), -1)
                return torch.cat((feat_final_raw, feat_agg_raw), dim=-1)
    
    def _calculate_emd_distance(self, expert_id):
        """Calculate EMD distance for specified expert
        
        Args:
            expert_id: 1, 2, or 3
        
        Returns:
            EMD distance tensor (53,) - scalar distance for each layer
        """
        if expert_id == 1:
            bn_mean, bn_var = self.bn_mean_expert1, self.bn_var_expert1
            in_mean, in_var = self.in_mean_expert1, self.in_var_expert1
        elif expert_id == 2:
            bn_mean, bn_var = self.bn_mean_expert2, self.bn_var_expert2
            in_mean, in_var = self.in_mean_expert2, self.in_var_expert2
        else:  # expert_id == 3
            bn_mean, bn_var = self.bn_mean_expert3, self.bn_var_expert3
            in_mean, in_var = self.in_mean_expert3, self.in_var_expert3
        
        if len(bn_mean) == 0 or len(in_mean) == 0:
            # 如果BN/IN统计量未收集，返回零张量
            device = next(self.parameters()).device
            return torch.zeros(53).to(device)
        
        EMD_list = []
        for i in range(len(bn_mean)):
            EMD_ = self.EMD(bn_mean[i], bn_var[i], in_mean[i], in_var[i])
            EMD_list.append(EMD_)
        
        return torch.cat(EMD_list, dim=-1) if EMD_list else torch.zeros(53).to(bn_mean[0].device)
    
    def _calculate_aggregation_weights(self, EMD_1, EMD_2, batch_size):
        """Calculate aggregation weights from EMD distances
        
        Args:
            EMD_1, EMD_2: EMD distance tensors (53,)
            batch_size: int, batch size to expand to
        
        Returns:
            weights: (batch_size, 2) tensor with softmax weights
        """
        # Use affine networks to predict weights (scalar outputs)
        n1 = self.affine2_expert1(self.affine1_expert1(EMD_1))  # (1,)
        n2 = self.affine2_expert2(self.affine1_expert2(EMD_2))  # (1,)
        
        # Concatenate and apply softmax
        weights_scalar = F.softmax(torch.cat((n1, n2), dim=-1), dim=-1)  # (2,)
        
        # Expand to batch size
        weights = weights_scalar.unsqueeze(0).expand(batch_size, -1)  # (batch_size, 2)
        return weights
            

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
        """Collect Instance Norm statistics for specific expert"""
        if expert_id == 1:
            self.in_mean_expert1 = []
            self.in_var_expert1 = []
            for module_name, value in self.base.state_dict().items():
                if 'mean_in' in module_name:
                    self.in_mean_expert1.append(value.detach())
                elif 'var_in' in module_name:
                    self.in_var_expert1.append(value.detach())
        elif expert_id == 2:
            self.in_mean_expert2 = []
            self.in_var_expert2 = []
            for module_name, value in self.base.state_dict().items():
                if 'mean_in' in module_name:
                    self.in_mean_expert2.append(value.detach())
                elif 'var_in' in module_name:
                    self.in_var_expert2.append(value.detach())
        elif expert_id == 3:
            self.in_mean_expert3 = []
            self.in_var_expert3 = []
            for module_name, value in self.base.state_dict().items():
                if 'mean_in' in module_name:
                    self.in_mean_expert3.append(value.detach())
                elif 'var_in' in module_name:
                    self.in_var_expert3.append(value.detach())
    
    def EMD(self, u1, c1_squ, u2, c2_squ):
        """Calculate Earth Mover's Distance between BN statistics
        
        Args:
            u1, c1_squ: mean and variance of expert's BN (shape: (C,))
            u2, c2_squ: mean and variance of current batch's IN (shape: (C,))
        
        Returns:
            EMD distance scalar tensor (shape: (1,))
        """
        device = u1.device if isinstance(u1, torch.Tensor) else next(self.parameters()).device
        
        u1 = u1.to(device)
        u2 = u2.to(device)
        c1_squ = c1_squ.to(device)
        c2_squ = c2_squ.to(device)
        
        # Both u1 and u2 are now (C,), calculate scalar distance
        W = ((u1 - u2).pow(2).sum() + 
             (c1_squ.pow(0.5) - c2_squ.pow(0.5)).pow(2).sum()).pow(0.5)
        
        return W.unsqueeze(0)  # Shape: (1,)
    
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
        
        KEY MECHANISM from META paper:
        - Only current expert's BN layers are in train mode (update statistics)
        - Other experts' BN layers are in eval mode (use frozen statistics)
        
        This ensures each expert learns domain-specific normalization statistics
        without being contaminated by other domains' data.
        
        Args:
            dominant_domain: 0 for Expert1, 1 for Expert2, 2 for Expert3
        """
        if dominant_domain == 0:
            self._set_bn_train(1)  # Expert1 BN -> train
            self._set_bn_eval(2)   # Expert2 BN -> eval
            self._set_bn_eval(3)   # Expert3 BN -> eval
        elif dominant_domain == 1:
            self._set_bn_eval(1)   # Expert1 BN -> eval
            self._set_bn_train(2)  # Expert2 BN -> train
            self._set_bn_eval(3)   # Expert3 BN -> eval
        else:  # dominant_domain == 2
            self._set_bn_eval(1)   # Expert1 BN -> eval
            self._set_bn_eval(2)   # Expert2 BN -> eval
            self._set_bn_train(3)  # Expert3 BN -> train
    
    def _set_bn_train(self, expert_id):
        """Set specific expert's BN layers to train mode
        
        Args:
            expert_id: 1 for Expert1 (bn11/21/31), 2 for Expert2 (bn12/22/32), 3 for Expert3 (bn13/23/33)
        """
        bn_names = [f'bn1{expert_id}', f'bn2{expert_id}', f'bn3{expert_id}']
        
        for name, module in self.base.named_modules():
            # Check Bottleneck BN layers
            for bn_name in bn_names:
                if bn_name == name.split('.')[-1]:  # Exact match on last component
                    module.train()
                    for p in module.parameters():
                        p.requires_grad_(True)
                    break
    
    def _set_bn_eval(self, expert_id):
        """Set specific expert's BN layers to eval mode (freeze statistics)
        
        Args:
            expert_id: 1 for Expert1 (bn11/21/31), 2 for Expert2 (bn12/22/32), 3 for Expert3 (bn13/23/33)
        """
        bn_names = [f'bn1{expert_id}', f'bn2{expert_id}', f'bn3{expert_id}']
        
        for name, module in self.base.named_modules():
            # Check Bottleneck BN layers
            for bn_name in bn_names:
                if bn_name == name.split('.')[-1]:  # Exact match on last component
                    module.eval()
                    for p in module.parameters():
                        p.requires_grad_(False)
                    break
