# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import math
import os
import pdb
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


class IN_cal(nn.Module):
    """
    Instance Normalization Statistics Calculator for META
    
    关键：保存per-sample的统计量，形状为(N, C)
    这样EMD可以计算每个样本与Expert的匹配度，实现动态权重
    
    META原始代码:
        self.mean_in = x_in.mean(-1)  # Shape: (N, C)
        self.var_in = x_in.var(-1)    # Shape: (N, C)
    
    注意：不使用register_buffer因为batch_size可能变化
    直接用属性存储统计量即可
    """
    def __init__(self, num_features, eps=1e-5, momentum=0.9, using_moving_average=True, using_bn=True,
                 last_gamma=False):
        super().__init__()
        self.num_features = num_features
        # 不使用register_buffer，因为batch_size可能变化
        # 直接用属性存储，每次forward时更新
        self.mean_in = None
        self.var_in = None

    def forward(self, x):
        N, C, H, W = x.size()
        x_in = x.view(N, C, -1)
        
        # 关键修复：保持per-sample的统计量，形状为(N, C)
        # 这与META原始代码一致：
        #   self.mean_in = x_in.mean(-1)  # (N, C)
        #   self.var_in = x_in.var(-1)    # (N, C)
        
        # 计算每个样本在每个channel上的mean和var
        # mean over spatial dimensions only, keep batch dimension
        self.mean_in = x_in.mean(-1).detach()  # Shape: (N, C)
        self.var_in = x_in.var(-1).detach()    # Shape: (N, C)
        
        return x
    
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        # Expert-specific Conv1 (position 1, experts 1-4)
        self.conv11 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.conv12 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.conv13 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.conv14 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.in1 = IN_cal(planes)
        self.bn11 = nn.BatchNorm2d(planes)
        self.bn12 = nn.BatchNorm2d(planes)
        self.bn13 = nn.BatchNorm2d(planes)
        self.bn14 = nn.BatchNorm2d(planes)
        # Expert-specific Conv2 (position 2, experts 1-4)
        self.conv21 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.conv22 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.conv23 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.conv24 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.in2 = IN_cal(planes)
        self.bn21 = nn.BatchNorm2d(planes)
        self.bn22 = nn.BatchNorm2d(planes)
        self.bn23 = nn.BatchNorm2d(planes)
        self.bn24 = nn.BatchNorm2d(planes)
        # Expert-specific Conv3 (position 3, experts 1-4)
        self.conv31 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.conv32 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.conv33 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.conv34 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.in3 = IN_cal(planes * self.expansion)
        self.bn31 = nn.BatchNorm2d(planes * self.expansion)
        self.bn32 = nn.BatchNorm2d(planes * self.expansion)
        self.bn33 = nn.BatchNorm2d(planes * self.expansion)
        self.bn34 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=False)

        self.se = nn.Identity()
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, ids=1):
        residual = x

        if ids == 1:
            out = self.conv11(x)
        elif ids == 2:
            out = self.conv12(x)
        elif ids == 3:
            out = self.conv13(x)
        else:
            out = self.conv14(x)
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

        if ids == 1:
            out = self.conv21(out)
        elif ids == 2:
            out = self.conv22(out)
        elif ids == 3:
            out = self.conv23(out)
        else:
            out = self.conv24(out)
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

        if ids == 1:
            out = self.conv31(out)
        elif ids == 2:
            out = self.conv32(out)
        elif ids == 3:
            out = self.conv33(out)
        else:
            out = self.conv34(out)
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
            # downsample: [conv1, conv2, conv3, conv4, IN_cal, BN1, BN2, BN3, BN4]
            if ids == 1:
                residual = self.downsample[0](x)
            elif ids == 2:
                residual = self.downsample[1](x)
            elif ids == 3:
                residual = self.downsample[2](x)
            else:
                residual = self.downsample[3](x)
            residual = self.downsample[4](residual)  # IN_cal
            if ids == 1:
                residual = self.downsample[5](residual)
            elif ids == 2:
                residual = self.downsample[6](residual)
            elif ids == 3:
                residual = self.downsample[7](residual)
            elif ids == 4:
                residual = self.downsample[8](residual)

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
        # Expert-specific stem conv
        self.conv11 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.conv12 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.conv13 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.conv14 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.in1 = IN_cal(64)
        self.bn11 = nn.BatchNorm2d(64) 
        self.bn12 = nn.BatchNorm2d(64)
        self.bn13 = nn.BatchNorm2d(64)
        self.bn14 = nn.BatchNorm2d(64)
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
            # downsample layout: [conv1, conv2, conv3, conv4, IN_cal, BN1, BN2, BN3, BN4]
            # indices 0-3: expert-specific Conv, 4: shared IN_cal, 5-8: expert-specific BN
            downsample = nn.ModuleList([
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 1
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 2
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 3
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 4
                IN_cal(planes * block.expansion),
                nn.BatchNorm2d(planes * block.expansion),  # expert 1
                nn.BatchNorm2d(planes * block.expansion),  # expert 2
                nn.BatchNorm2d(planes * block.expansion),  # expert 3
                nn.BatchNorm2d(planes * block.expansion),  # expert 4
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
            # Same 9-element layout as _make_layer:
            # [conv1, conv2, conv3, conv4, IN_cal, BN1, BN2, BN3, BN4]
            downsample = nn.ModuleList([
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 1
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 2
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 3
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),  # expert 4
                IN_cal(planes * block.expansion),
                nn.BatchNorm2d(planes * block.expansion),  # expert 1
                nn.BatchNorm2d(planes * block.expansion),  # expert 2
                nn.BatchNorm2d(planes * block.expansion),  # expert 3
                nn.BatchNorm2d(planes * block.expansion),  # expert 4
            ])

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.ModuleList(layers)

    def forward(self, x, ids=1):
        if ids == 1:
            x = self.conv11(x)
        elif ids == 2:
            x = self.conv12(x)
        elif ids == 3:
            x = self.conv13(x)
        else:
            x = self.conv14(x)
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
        """Load pretrained ImageNet parameters into expert-specific conv/bn.

        Key mapping (new per-expert → pretrained shared):
          Top-level:
            conv1{e}.weight      → conv1.weight
            bn1{e}.xxx           → bn1.xxx
          In layers:
            layer*.*.conv{p}{e}.xxx          → layer*.*.conv{p}.xxx
            layer*.*.bn{p}{e}.xxx            → layer*.*.bn{p}.xxx
            layer*.*.downsample.[0-3].xxx    → layer*.*.downsample.0.xxx  (expert convs)
            layer*.*.downsample.4.*          → skip  (IN_cal)
            layer*.*.downsample.[5-8].xxx    → layer*.*.downsample.1.xxx  (expert BNs)
        """
        model = self
        model_dict = self.state_dict()
        modelW = torch.load(model_path)
        tarNames = set()
        for name in modelW.keys():
            if name.startswith("module"):
                tarNames.add(".".join(name.split(".")[1:]))
            else:
                tarNames.add(name)

        for name_t, param_t in model_dict.items():
            name_t_oral = name_t
            parts = name_t.split('.')
            pretrain_key = None

            if name_t.startswith('layer'):
                layer_name = parts[0]
                block_num  = parts[1]
                if len(parts) < 3:
                    continue
                sub = parts[2]

                if (sub.startswith('conv') and len(sub) == 6
                        and sub[4].isdigit() and sub[5].isdigit()):
                    # conv{pos}{expert}.xxx → conv{pos}.xxx
                    conv_pos = sub[4]
                    param_name = '.'.join(parts[3:])
                    pretrain_key = f"{layer_name}.{block_num}.conv{conv_pos}.{param_name}"

                elif (sub.startswith('bn') and len(sub) == 4
                      and sub[2].isdigit() and sub[3].isdigit()):
                    # bn{pos}{expert}.xxx → bn{pos}.xxx
                    bn_pos = sub[2]
                    param_name = '.'.join(parts[3:])
                    pretrain_key = f"{layer_name}.{block_num}.bn{bn_pos}.{param_name}"

                elif sub == 'downsample' and len(parts) >= 5:
                    ds_idx = int(parts[3])
                    param_name = '.'.join(parts[4:])
                    if ds_idx <= 3:
                        # expert convs 0-3 → pretrained downsample.0
                        pretrain_key = f"{layer_name}.{block_num}.downsample.0.{param_name}"
                    elif ds_idx == 4:
                        pretrain_key = None  # IN_cal, skip
                    else:
                        # expert BNs 5-8 → pretrained downsample.1
                        pretrain_key = f"{layer_name}.{block_num}.downsample.1.{param_name}"
                else:
                    pretrain_key = None  # in*, se, relu, etc.

            elif (parts[0].startswith('conv1') and len(parts[0]) == 6
                  and parts[0][5].isdigit()):
                # conv1{e}.xxx → conv1.xxx
                param_name = '.'.join(parts[1:])
                pretrain_key = f"conv1.{param_name}"

            elif (parts[0].startswith('bn1') and len(parts[0]) == 4
                  and parts[0][3].isdigit()):
                # bn1{e}.xxx → bn1.xxx
                param_name = '.'.join(parts[1:])
                pretrain_key = f"bn1.{param_name}"

            else:
                pretrain_key = None  # in1, maxpool, etc.

            if pretrain_key is None:
                continue

            module_pretrain_key = 'module.' + pretrain_key
            if pretrain_key in modelW:
                set_param(model, name_t_oral, modelW[pretrain_key])
            elif module_pretrain_key in modelW:
                set_param(model, name_t_oral, modelW[module_pretrain_key])
            else:
                if ('num_batches_tracked' not in name_t_oral
                        and 'mean_in' not in name_t_oral
                        and 'var_in' not in name_t_oral):
                    print(name_t_oral, '->', pretrain_key, '(not found in pretrained)')
                continue


    def _model_key_to_pretrain_key(self, model_key):
        """将模型的key映射到ImageNet预训练模型的key

        新版 per-expert conv/bn 命名规则：
          conv1{e}.weight              → conv1.weight
          bn1{e}.xxx                   → bn1.xxx
          layer*.*.conv{p}{e}.xxx      → layer*.*.conv{p}.xxx
          layer*.*.bn{p}{e}.xxx        → layer*.*.bn{p}.xxx
          layer*.*.downsample.[0-3].x  → layer*.*.downsample.0.x  (expert convs)
          layer*.*.downsample.4.*      → None  (IN_cal)
          layer*.*.downsample.[5-8].x  → layer*.*.downsample.1.x  (expert BNs)
        """
        parts = model_key.split('.')

        # 1. 顶层 conv1{e} → conv1
        if (parts[0].startswith('conv1') and len(parts[0]) == 6 and parts[0][5].isdigit()):
            return 'conv1.' + '.'.join(parts[1:])

        # 2. 顶层 bn1{e} → bn1
        if (parts[0].startswith('bn1') and len(parts[0]) == 4 and parts[0][3].isdigit()):
            return 'bn1.' + '.'.join(parts[1:])

        # 3. Layer 内参数
        if model_key.startswith('layer'):
            if len(parts) < 3:
                return None
            layer_name = parts[0]
            block_num  = parts[1]
            sub        = parts[2]

            # conv{p}{e}  (length 6, digits at [4] and [5])
            if (sub.startswith('conv') and len(sub) == 6
                    and sub[4].isdigit() and sub[5].isdigit()):
                conv_pos = sub[4]
                return f"{layer_name}.{block_num}.conv{conv_pos}.{'.'.join(parts[3:])}"

            # bn{p}{e}  (length 4, digits at [2] and [3])
            if (sub.startswith('bn') and len(sub) == 4
                    and sub[2].isdigit() and sub[3].isdigit()):
                bn_pos = sub[2]
                return f"{layer_name}.{block_num}.bn{bn_pos}.{'.'.join(parts[3:])}"

            # in* → skip
            if sub.startswith('in'):
                return None

            # downsample
            if sub == 'downsample' and len(parts) >= 5:
                ds_idx = int(parts[3])
                ds_suffix = '.'.join(parts[4:])
                if ds_idx <= 3:
                    return f"{layer_name}.{block_num}.downsample.0.{ds_suffix}"
                elif ds_idx == 4:
                    return None  # IN_cal
                else:
                    return f"{layer_name}.{block_num}.downsample.1.{ds_suffix}"

            return None  # se, relu, etc.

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
                    name_t = name_t
                elif 'downsample' in name_t:
                    name_t = name_t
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