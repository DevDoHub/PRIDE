# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import math
import os
import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BatchNormWithMoments(nn.BatchNorm2d):
    """Extended BatchNorm that tracks skewness and kurtosis
    
    高阶矩扩展的BatchNorm：
    - running_skew: 偏度（3阶矩），反映分布的非对称性
    - running_kurt: 峰度（4阶矩），反映分布的尾部厚度
    
    这些高阶统计量用于更精确的域差异度量（EMD计算）
    """
    
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, 
                 track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
        if track_running_stats:
            # ⭐ 修复：使用零张量初始化，与running_mean/running_var保持一致
            # 正态分布的偏度=0，峰度=0（excess kurtosis）
            self.register_buffer('running_skew', torch.zeros(num_features))
            self.register_buffer('running_kurt', torch.zeros(num_features))
            # 标记是否已初始化（用于首次forward时的特殊处理）
            self.register_buffer('_moments_initialized', torch.tensor(False))
        else:
            self.register_buffer('running_skew', None)
            self.register_buffer('running_kurt', None)
            self.register_buffer('_moments_initialized', None)
    
    def forward(self, input):
        """
        Args:
            input: (N, C, H, W)
        """
        self._check_input_dim(input)
        
        # exponential_average_factor is set to self.momentum
        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.add_(1)
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        if self.training:
            bn_training = True
        else:
            bn_training = (self.running_mean is None) and (self.running_var is None)

        # ===== 计算高阶矩 (在no_grad下) =====
        if self.training and self.track_running_stats:
            with torch.no_grad():
                N, C, H, W = input.size()
                
                # 重塑为 (C, N*H*W) - 计算整个batch的统计量
                x_reshaped = input.permute(1, 0, 2, 3).contiguous().view(C, -1)
                
                # 计算均值和方差
                mean = x_reshaped.mean(1)  # (C,)
                var = x_reshaped.var(1, unbiased=False)  # (C,)
                
                # 标准化
                std = torch.sqrt(var + self.eps)
                x_normalized = (x_reshaped - mean.unsqueeze(1)) / (std.unsqueeze(1) + self.eps)
                
                # 计算偏度 (skewness): E[(X-μ)³/σ³]
                # skew = 0: 对称分布 (如正态分布)
                # skew > 0: 右偏 (长尾在右侧)
                # skew < 0: 左偏 (长尾在左侧)
                skew = (x_normalized ** 3).mean(1)  # (C,)
                
                # 计算峰度 (excess kurtosis): E[(X-μ)⁴/σ⁴] - 3
                # kurt = 0: 正态分布
                # kurt > 0: 尖峰分布 (重尾)
                # kurt < 0: 平坦分布 (轻尾)
                kurt = (x_normalized ** 4).mean(1) - 3.0  # (C,)
                
                # 指数移动平均更新
                # 由于现在初始化为零张量而非None，直接更新即可
                self.running_skew = (1 - exponential_average_factor) * self.running_skew + \
                                   exponential_average_factor * skew
                self.running_kurt = (1 - exponential_average_factor) * self.running_kurt + \
                                   exponential_average_factor * kurt

        # ===== 调用标准的batch_norm =====
        return F.batch_norm(
            input,
            self.running_mean if not self.training or self.track_running_stats else None,
            self.running_var if not self.training or self.track_running_stats else None,
            self.weight,
            self.bias,
            bn_training,
            exponential_average_factor,
            self.eps,
        )
        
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


class IN_cal(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.9, using_moving_average=True, using_bn=True,
                 last_gamma=False):
        super().__init__()

        # 原有的均值和方差
        self.mean_in = None
        self.var_in = None
        self.skew_in = None
        self.kurt_in = None
        self.spatial_size = None  # ⭐ H×W, 用于CF-W₂可靠性加权
        
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.size()
        self.spatial_size = H * W  # ⭐ 记录空间分辨率
        x_in = x.view(N, C, -1)  # (N, C, H*W)

        # 计算均值 (N, C)
        self.mean_in = x_in.mean(-1)
        
        # 计算方差 (N, C)
        self.var_in = x_in.var(-1, unbiased=False)  # 使用总体方差
        
        # 计算标准差 (避免除零)
        std_in = torch.sqrt(self.var_in + self.eps)  # (N, C)
        
        # 标准化数据: (X - μ) / σ
        x_centered = x_in - self.mean_in.unsqueeze(-1)  # (N, C, H*W)
        x_normalized = x_centered / (std_in.unsqueeze(-1) + self.eps)  # (N, C, H*W)
        
        # 计算偏度 (skewness): E[(X-μ)³/σ³]
        # skew = 0: 对称分布
        # skew > 0: 右偏 (长尾在右)
        # skew < 0: 左偏 (长尾在左)
        self.skew_in = (x_normalized ** 3).mean(-1)  # (N, C)
        
        # 计算峰度 (kurtosis): E[(X-μ)⁴/σ⁴] - 3 (excess kurtosis)
        # kurt = 0: 与正态分布相同
        # kurt > 0: 重尾分布 (比正态分布更尖锐)
        # kurt < 0: 轻尾分布 (比正态分布更平坦)
        self.kurt_in = (x_normalized ** 4).mean(-1) - 3.0  # (N, C)
        
        return x
    
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.in1 = IN_cal(planes)
        self.bn11 = BatchNormWithMoments(planes)
        self.bn12 = BatchNormWithMoments(planes)
        self.bn13 = BatchNormWithMoments(planes)
        self.bn14 = BatchNormWithMoments(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.in2 = IN_cal(planes)
        self.bn21 = BatchNormWithMoments(planes)
        self.bn22 = BatchNormWithMoments(planes)
        self.bn23 = BatchNormWithMoments(planes)
        self.bn24 = BatchNormWithMoments(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.in3 = IN_cal(planes * self.expansion)
        self.bn31 = BatchNormWithMoments    (planes * self.expansion)
        self.bn32 = BatchNormWithMoments(planes * self.expansion)
        self.bn33 = BatchNormWithMoments(planes * self.expansion)
        self.bn34 = BatchNormWithMoments(planes * self.expansion)
        self.relu = nn.ReLU(inplace=False)

        self.se = nn.Identity()
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, ids=1):
        residual = x

        out = self.conv1(x)
        out = self.in1(out)
        if ids == 1:
            out = self.bn11(out)
        elif ids == 2:
            out = self.bn12(out)
        elif ids == 3:
            out = self.bn13(out)
        elif ids == 4:
            out = self.bn14(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.in2(out)
        if ids == 1:
            out = self.bn21(out)
        elif ids == 2:
            out = self.bn22(out)
        elif ids == 3:
            out = self.bn23(out)
        elif ids == 4:
            out = self.bn24(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.in3(out)
        if ids == 1:
            out = self.bn31(out)
        elif ids == 2:
            out = self.bn32(out)
        elif ids == 3:
            out = self.bn33(out)
        elif ids == 4:
            out = self.bn34(out)
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample[0](x)
            residual = self.downsample[1](residual)
            if ids == 1:
                residual = self.downsample[2](residual)
            elif ids == 2:
                residual = self.downsample[3](residual)
            elif ids == 3:
                residual = self.downsample[4](residual)
            elif ids == 4:
                residual = self.downsample[5](residual)

        out += residual
        out = self.relu(out)

        return out
            
class Bottleneck_agg_bn(nn.Module):
    """Bottleneck with BatchNorm for Global Branch layer3 (res_conv4)
    
    META论文: Global-Bn block is the same as res_conv4
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_agg_bn, self).__init__()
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


class Bottleneck_agg_in(nn.Module):
    """Bottleneck with InstanceNorm for Global Branch layer4 (res_conv5)
    
    META论文关键设计:
    "We replace all the BN layers in the res_conv5 with IN layers to build the Global-In block"
    
    IN的作用: 过滤域特定的style信息，提取域不变特征
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_agg_in, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        # ⭐ 使用 InstanceNorm 替代 BatchNorm ⭐
        self.bn1 = nn.InstanceNorm2d(planes, affine=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.InstanceNorm2d(planes, affine=True)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.InstanceNorm2d(planes * 4, affine=True)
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


# 保持向后兼容
Bottleneck_agg = Bottleneck_agg_bn
    
class ResNet(nn.Module):
    def __init__(self, last_stride=2, block=Bottleneck, layers=[3, 4, 6, 3]):
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.in1 = IN_cal(64)
        self.bn11 = BatchNormWithMoments(64) 
        self.bn12 = BatchNormWithMoments(64)
        self.bn13 = BatchNormWithMoments(64)
        self.bn14 = BatchNormWithMoments(64)
        self.relu = nn.ReLU(inplace=False)
        # self.relu = nn.ReLU(inplace=True)   # add missed relu
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(
            block, 512, layers[3], stride=last_stride)
        
        # self.global_local_encoder_4 = GlobalLocalEncoder(in_channels=1024, mid_channels=1024, num_domains=2)
        # self.global_local_encoder_3 = GlobalLocalEncoder(in_channels=1024, mid_channels=1024, num_domains=2)


    def _make_layer(self, block, planes, blocks, stride=1, bn_norm="BN", with_ibn=False, with_se=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.ModuleList([
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                IN_cal(planes * block.expansion),
                BatchNormWithMoments(planes * block.expansion), 
                BatchNormWithMoments(planes * block.expansion),
                BatchNormWithMoments(planes * block.expansion),
                BatchNormWithMoments(planes * block.expansion),
            ])

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.ModuleList(layers)

    def _make_layer_expert(self, block, planes, blocks, stride=1, bn_norm="BN", with_ibn=False, with_se=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.ModuleList([
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                IN_cal(planes * block.expansion),
                BatchNormWithMoments(planes * block.expansion),
                BatchNormWithMoments(planes * block.expansion),
                BatchNormWithMoments(planes * block.expansion),
            ])

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.ModuleList(layers)

    def forward(self, x, ids=1):
        x = self.conv1(x)
        x = self.in1(x)
        if ids == 1:
            x = self.bn11(x)
        elif ids == 2:
            x = self.bn12(x)
        elif ids == 3:
            x = self.bn13(x)
        elif ids == 4:
            x = self.bn14(x)
        else:
            # 默认使用 bn11
            x = self.bn11(x)
        x = self.relu(x)

        x = self.maxpool(x)

        for layer in self.layer1:
            x = layer(x, ids)

        for layer in self.layer2:
            x = layer(x, ids)

        if ids == 4:
            return x
            
        for layer in self.layer3:
            x = layer(x, ids)

        for layer in self.layer4:
            x = layer(x, ids)

        return x
    
    def load_param(self, model_path):
        """Load pretrained parameters from ImageNet model
        
        ⭐⭐⭐ 关键修复：与META原始代码copyWeight函数完全一致 ⭐⭐⭐
        
        META原始代码的BN命名规则：
        - 模型结构：bn{position}{expert_id}，例如 bn11, bn12, bn13, bn14
        - ImageNet预训练：bn{position}，例如 bn1, bn2, bn3
        
        映射规则：
        1. 顶层 bn1.weight -> bn11/bn12/bn13/bn14.weight
        2. Bottleneck内 layer1.0.bn1.weight -> layer10.bn11/bn12/bn13/bn14.weight
        3. downsample layer1.0.downsample.1.weight -> layer10.downsample.2/3/4/5.weight
        """
    def load_param(self, model_path):
        """Load pretrained parameters for ResNet_agg (layer3 & layer4 only)
        
        Handles IBN-Net structure:
        - layer3.*.bn1.BN.weight -> layer3.*.bn1.weight (use BN part, ignore IN)
        - layer4.*.bn*.weight -> layer4.*.bn*.weight (direct match)
        """
        model = self
        model_dict = self.state_dict()
        modelW = torch.load(model_path)
        curName = []
        for i in modelW.keys():
            curName.append(i)
        tarNames = set()

        for name in modelW.keys():
            # print(name)
            if name.startswith("module"):
                tarNames.add(".".join(name.split(".")[1:]))
            else:
                tarNames.add(name)
        
        for name_t, param_t in model_dict.items():
            
            name_t_oral = name_t  # conv1.weight; bn1_1.weight; layer1_0.conv1.weight; layer1_0.bn1_1.weight; layer1_0.bn1_1.running_mean; layer1_0.downsample.2.weight; layer1_0.downsample.2.running_var

    # conv1.weight; bn11.weight; layer10.conv1.weight; layer10.bn11.weight; layer10.bn11.running_mean; layer10.downsample.2.weight; layer10.downsample.2.running_var

            if 'layer' in name_t:
                if 'bn' in name_t:
                    name_t = name_t.split('.')[0] + '.' + name_t.split('.')[1][-1] + '.' + name_t.split('.')[-2][:-1] + '.' + name_t.split('.')[-1]
                elif 'downsample' in name_t:
                    name_t = name_t.split('.')[0] + '.' + name_t.split('.')[1][-1] + '.' + name_t.split('.')[2]  + '.' + name_t.split('.')[3]  + '.' + name_t.split('.')[4]
                    if '2.weight' in name_t or '3.weight' in name_t or '4.weight' in name_t or '5.weight' in name_t or '2.bias' in name_t or '3.bias' in name_t or '4.bias' in name_t  or '5.bias' in name_t or '2.running' in name_t or '3.running' in name_t or '4.running' in name_t or '5.running' in name_t:
                        name_t = name_t.split('downsample')[0] + 'downsample.1.' + name_t.split('.')[-1]

            elif 'bn11' in name_t or 'bn12' in name_t or 'bn13' in name_t or 'bn14' in name_t:
                name_t = name_t.split('.')[0][:-1] + '.' + name_t.split('.')[-1]

            module_name_t = 'module.' + name_t

            if name_t in modelW:
                param = modelW[name_t]
                set_param(model, name_t_oral, param)
            elif module_name_t in modelW:
                param = modelW['module.' + name_t]
                set_param(model, name_t_oral, param)
            else:
                if 'num_batches_tracked' not in name_t_oral and 'mean_in' not in name_t_oral and 'var_in' not in name_t_oral:
                    print(name_t_oral, name_t)
                continue


    def _model_key_to_pretrain_key(self, model_key):
        """将模型的key映射到ImageNet预训练模型的key
        
        ⭐⭐⭐ 关键修复：正确处理ModuleList的命名格式 ⭐⭐⭐
        
        模型key格式 (使用nn.ModuleList)：
        - conv1.weight
        - bn11.weight / bn12.weight / bn13.weight / bn14.weight
        - layer1.0.conv1.weight
        - layer1.0.bn11.weight / layer1.0.bn12.weight / ...
        - layer1.0.downsample.0.weight (Conv)
        - layer1.0.downsample.1.mean_in (IN_cal - skip)
        - layer1.0.downsample.2.weight (BN for Expert1)
        - layer1.0.downsample.3.weight (BN for Expert2)
        - ...
        
        预训练key格式（标准ResNet）：
        - conv1.weight
        - bn1.weight
        - layer1.0.conv1.weight
        - layer1.0.bn1.weight
        - layer1.0.downsample.0.weight (Conv)
        - layer1.0.downsample.1.weight (BN)
        """
        # 1. 顶层conv1 - 直接匹配
        if model_key.startswith('conv1.'):
            return model_key
        
        # 2. 顶层bn11/bn12/bn13/bn14 -> bn1
        if model_key.startswith('bn1') and len(model_key) > 3 and model_key[3].isdigit():
            # bn11.weight -> bn1.weight, bn14.running_mean -> bn1.running_mean
            suffix = model_key[4:]  # .weight, .bias, .running_mean, etc.
            return 'bn1' + suffix
        
        # 3. Layer内的参数 (格式: layer1.0.xxx)
        if model_key.startswith('layer'):
            parts = model_key.split('.')
            if len(parts) < 3:
                return None
            
            # layer1.0.conv1.weight -> ['layer1', '0', 'conv1', 'weight']
            layer_name = parts[0]  # 'layer1', 'layer2', etc.
            block_num = parts[1]   # '0', '1', '2', ...
            remaining_parts = parts[2:]  # ['conv1', 'weight'] 或 ['bn11', 'weight'] 等
            
            if len(remaining_parts) == 0:
                return None
            
            first_part = remaining_parts[0]
            
            # 3a. Conv层 - 直接映射
            if first_part.startswith('conv'):
                # layer1.0.conv1.weight -> layer1.0.conv1.weight (直接匹配)
                return model_key
            
            # 3b. BN层 (bn11, bn12, bn13, bn14, bn21, bn22, ... 等)
            if first_part.startswith('bn') and len(first_part) == 4 and first_part[2].isdigit() and first_part[3].isdigit():
                # bn11.weight -> bn1.weight, bn23.running_mean -> bn2.running_mean
                # layer1.0.bn11.weight -> layer1.0.bn1.weight
                bn_position = first_part[2]  # '1', '2', '3'
                bn_suffix = '.'.join(remaining_parts[1:])  # 'weight', 'running_mean', etc.
                return f"{layer_name}.{block_num}.bn{bn_position}.{bn_suffix}"
            
            # 3c. IN层 - 跳过
            if first_part.startswith('in'):
                return None
            
            # 3d. Downsample层
            if first_part == 'downsample':
                if len(remaining_parts) < 2:
                    return None
                ds_idx = remaining_parts[1]  # '0', '1', '2', '3', '4', '5'
                ds_suffix = '.'.join(remaining_parts[2:])  # 'weight', 'running_mean', etc.
                
                # downsample.0 = Conv - 直接映射
                if ds_idx == '0':
                    return f"{layer_name}.{block_num}.downsample.0.{ds_suffix}"
                
                # downsample.1 = IN_cal - 跳过
                if ds_idx == '1':
                    return None
                
                # downsample.2,3,4,5 = Expert1,2,3,4的BN -> 预训练的downsample.1
                if ds_idx in ['2', '3', '4', '5']:
                    return f"{layer_name}.{block_num}.downsample.1.{ds_suffix}"
            
            # 3e. SE层或其他 - 跳过
            return None
        
        # 其他情况 - 跳过
        return None
    
    def random_init(self):
        """Random initialization for weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                nn.init.normal_(m.weight, 0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

class ResNet_agg(nn.Module):
    """Global Branch for META
    
    META论文的关键设计:
    - layer3 (res_conv4): 使用 BN (Global-Bn block)
    - layer4 (res_conv5): 使用 IN (Global-In block) ⭐关键⭐
    
    "We replace all the BN layers in the res_conv5 with IN layers to build the Global-In block"
    """
    def __init__(self, last_stride=2, block=Bottleneck_agg_bn, layers=[3, 4, 6, 3]):
        # layer2输出是512维（128*4），所以agg从512开始
        self.inplanes = 512
        super().__init__()

        # layer3 使用 BN (Global-Bn)
        self.layer3 = self._make_layer_bn(Bottleneck_agg_bn, 256, layers[2], stride=2)
        
        # ⭐ layer4 使用 IN (Global-In) - META论文关键设计 ⭐
        self.layer4 = self._make_layer_in(Bottleneck_agg_in, 512, layers[3], stride=last_stride)
        
        
        # self.global_local_encoder_4 = GlobalLocalEncoder(in_channels=1024, mid_channels=1024, num_domains=2)
        # self.global_local_encoder_3 = GlobalLocalEncoder(in_channels=1024, mid_channels=1024, num_domains=2)

    def _make_layer_bn(self, block, planes, blocks, stride=1):
        """Make layer with BatchNorm (for layer3/Global-Bn)"""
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

        return nn.ModuleList(layers)
    
    def _make_layer_in(self, block, planes, blocks, stride=1):
        """Make layer with InstanceNorm (for layer4/Global-In)
        
        META论文: "We replace all the BN layers in the res_conv5 with IN layers"
        """
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            # ⭐ downsample也要用IN ⭐
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm2d(planes * block.expansion, affine=True), 
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.ModuleList(layers)

    def _make_layer(self, block, planes, blocks, stride=1, bn_norm="BN", with_ibn=False, with_se=False):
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

        return nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layer3:
            x = layer(x)

        for layer in self.layer4:
            x = layer(x)

        return x
    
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
        """Load pretrained parameters for ResNet_agg (layer3 & layer4 only)
        
        Handles IBN-Net structure:
        - layer3.*.bn1.BN.weight -> layer3.*.bn1.weight (use BN part, ignore IN)
        - layer4.*.bn*.weight -> layer4.*.bn*.weight (direct match)
        """
        model = self
        model_dict = self.state_dict()
        modelW = torch.load(model_path)
        curName = []
        for i in modelW.keys():
            curName.append(i)
        tarNames = set()

        for name in modelW.keys():
            # print(name)
            if name.startswith("module"):
                tarNames.add(".".join(name.split(".")[1:]))
            else:
                tarNames.add(name)
        
        for name_t, param_t in model_dict.items():
            
            name_t_oral = name_t  # conv1.weight; bn1_1.weight; layer1_0.conv1.weight; layer1_0.bn1_1.weight; layer1_0.bn1_1.running_mean; layer1_0.downsample.2.weight; layer1_0.downsample.2.running_var

    # conv1.weight; bn11.weight; layer10.conv1.weight; layer10.bn11.weight; layer10.bn11.running_mean; layer10.downsample.2.weight; layer10.downsample.2.running_var

            if 'layer' in name_t:
                if 'bn' in name_t:
                    name_t = name_t.split('.')[0] + '.' + name_t.split('.')[1][-1] + '.' + name_t.split('.')[-2][:-1] + '.' + name_t.split('.')[-1]
                elif 'downsample' in name_t:
                    name_t = name_t.split('.')[0] + '.' + name_t.split('.')[1][-1] + '.' + name_t.split('.')[2]  + '.' + name_t.split('.')[3]  + '.' + name_t.split('.')[4]
                    if '2.weight' in name_t or '3.weight' in name_t or '4.weight' in name_t or '5.weight' in name_t or '2.bias' in name_t or '3.bias' in name_t or '4.bias' in name_t  or '5.bias' in name_t or '2.running' in name_t or '3.running' in name_t or '4.running' in name_t or '5.running' in name_t:
                        name_t = name_t.split('downsample')[0] + 'downsample.1.' + name_t.split('.')[-1]

            elif 'bn11' in name_t or 'bn12' in name_t or 'bn13' in name_t or 'bn14' in name_t:
                name_t = name_t.split('.')[0][:-1] + '.' + name_t.split('.')[-1]

            module_name_t = 'module.' + name_t

            if name_t in modelW:
                param = modelW[name_t]
                set_param(model, name_t_oral, param)
            elif module_name_t in modelW:
                param = modelW['module.' + name_t]
                set_param(model, name_t_oral, param)
            else:
                if 'num_batches_tracked' not in name_t_oral and 'mean_in' not in name_t_oral and 'var_in' not in name_t_oral:
                    print(name_t_oral, name_t)
                continue
    def random_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                nn.init.normal_(m.weight, 0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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

def set_param(curr_mod, name, param):
    if '.' in name:
        n = name.split('.')
        module_name = n[0]
        rest = '.'.join(n[1:])
        for name, mod in curr_mod.named_children():
            if module_name == name:
                set_param(mod, rest, param)
                break
    else:
        if name == 'weight':
            curr_mod.weight.data = param
        elif name == 'bias':
            curr_mod.bias.data = param
        elif name == 'running_mean':
            curr_mod.running_mean.data = param
        elif name == 'running_var':
            curr_mod.running_var.data = param
        else:
            pdb.set_trace()