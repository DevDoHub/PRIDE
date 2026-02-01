#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CUHK-SYSU 数据集预处理脚本 (完整版)
从 Person.mat 提取所有 11934 人的裁剪图像

与原来的 xx.py 区别：
- xx.py 使用 Train.mat (5532人, 15088图)
- 本脚本使用 Person.mat (11934人, 34574图) <- META 原始配置需要这个！

使用方法:
    python scripts/prepare_cuhksysu_full.py --data_dir data/cuhk-sysu
"""

import os
import os.path as osp
import argparse
import numpy as np
from PIL import Image


def extract_person_crops(data_dir, output_dir=None):
    """
    从 Person.mat 提取所有人物裁剪图像
    """
    try:
        import scipy.io as sio
    except ImportError:
        print("错误: 需要安装scipy库")
        print("请运行: pip install scipy")
        return
    
    # 设置路径
    img_dir = osp.join(data_dir, 'Image', 'SSM')
    anno_dir = osp.join(data_dir, 'annotation')
    
    if output_dir is None:
        output_dir = osp.join(data_dir, 'cropped_images')  # META 期望的目录名
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 检查必要文件
    person_mat = osp.join(anno_dir, 'Person.mat')
    
    if not osp.exists(person_mat):
        raise FileNotFoundError(f"Person.mat 未找到: {person_mat}")
    
    if not osp.exists(img_dir):
        raise FileNotFoundError(f"图像目录未找到: {img_dir}")
    
    print("加载 Person.mat...")
    person_data = sio.loadmat(person_mat)
    persons = person_data['Person'].squeeze()
    
    print(f"总人数: {len(persons)}")
    
    crop_count = 0
    person_count = 0
    
    for idx, person in enumerate(persons):
        try:
            # 提取人物ID
            pid_value = person['idname']
            if isinstance(pid_value, np.ndarray):
                if pid_value.size == 1:
                    pid_str = str(pid_value.flat[0])
                else:
                    pid_str = str(pid_value[0])
            else:
                pid_str = str(pid_value)
            
            pid_str = pid_str.strip("[]'\"")
            
            # 从 'p1234' 格式提取数字
            if pid_str.startswith('p'):
                pid = int(pid_str[1:])
            else:
                pid = int(pid_str)
        except Exception as e:
            if idx < 5:
                print(f"警告: 无法解析person ID {idx}: {e}")
            pid = idx + 1
        
        # 获取该人物的所有场景
        try:
            scenes = person['scene']
            if scenes.size == 0:
                continue
            
            # 解析scenes结构
            if len(scenes.shape) == 2:
                num_scenes = scenes.shape[1]
            else:
                num_scenes = 1
        except Exception as e:
            if idx < 10:
                print(f"警告: 无法访问person {pid}的scene: {e}")
            continue
        
        person_crops = 0
        
        for scene_idx in range(num_scenes):
            try:
                # 从(1, N)数组中提取场景
                if len(scenes.shape) == 2:
                    scene = scenes[0, scene_idx]
                else:
                    scene = scenes[scene_idx]
                
                # 提取图像名称
                im_name_raw = scene['imname']
                if hasattr(im_name_raw, 'flat'):
                    im_name = str(im_name_raw.flat[0])
                elif isinstance(im_name_raw, np.ndarray):
                    im_name = str(im_name_raw[0]) if len(im_name_raw) > 0 else str(im_name_raw)
                else:
                    im_name = str(im_name_raw)
                
                # 获取边界框
                idlocate = scene['idlocate'].flatten()
                
                if len(idlocate) < 4:
                    continue
                
                xmin = int(idlocate[0])
                ymin = int(idlocate[1])
                width = int(idlocate[2])
                height = int(idlocate[3])
                
                if width <= 0 or height <= 0:
                    continue
                
                # 加载图像
                img_path = osp.join(img_dir, im_name)
                if not osp.exists(img_path):
                    continue
                
                img = Image.open(img_path).convert('RGB')
                img_width, img_height = img.size
                
                # MATLAB 1-based -> 0-based
                xmin = max(0, xmin - 1)
                ymin = max(0, ymin - 1)
                xmax = min(img_width, xmin + width)
                ymax = min(img_height, ymin + height)
                
                if xmax - xmin < 10 or ymax - ymin < 10:
                    continue
                
                # 裁剪
                person_crop = img.crop((xmin, ymin, xmax, ymax))
                
                # 保存格式: p{pid}_s{scene_idx}.jpg (META期望的格式)
                crop_name = f"p{pid}_s{scene_idx}.jpg"
                save_path = osp.join(output_dir, crop_name)
                
                person_crop.save(save_path)
                crop_count += 1
                person_crops += 1
                
            except Exception as e:
                if idx < 5:
                    print(f"警告: 处理person {pid} scene {scene_idx}时出错: {e}")
                continue
        
        if person_crops > 0:
            person_count += 1
        
        if (idx + 1) % 1000 == 0:
            print(f"已处理 {idx + 1}/{len(persons)} 个人物, 提取 {crop_count} 张裁剪图像")
    
    print(f"\n完成!")
    print(f"  处理人数: {person_count}")
    print(f"  提取裁剪图像数: {crop_count}")
    print(f"  保存位置: {output_dir}")
    
    return crop_count


def main():
    parser = argparse.ArgumentParser(description='CUHK-SYSU数据集预处理 (完整版)')
    parser.add_argument('--data_dir', type=str, 
                        default='data/cuhk-sysu',
                        help='CUHK-SYSU数据集根目录')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录 (默认: data_dir/cropped_images)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CUHK-SYSU 数据集预处理 (完整版 - 使用 Person.mat)")
    print("=" * 60)
    print(f"数据集目录: {args.data_dir}")
    
    if not osp.exists(args.data_dir):
        print(f"错误: 数据集目录不存在: {args.data_dir}")
        return
    
    extract_person_crops(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
