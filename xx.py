#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CUHK-SYSU 数据集预处理脚本
从场景图像中提取人物裁剪图像用于Person Re-ID训练

使用方法:
    python scripts/prepare_cuhksysu.py --data_dir /path/to/cuhk-sysu
"""

import os
import os.path as osp
import argparse
import numpy as np
from PIL import Image


def extract_person_crops(data_dir, output_dir=None):
    """
    从CUHK-SYSU数据集中提取人物裁剪图像
    
    Args:
        data_dir: CUHK-SYSU数据集根目录
        output_dir: 输出目录，默认为 data_dir/processed/bounding_box_train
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
        output_dir = osp.join(data_dir, 'processed', 'bounding_box_train')
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 检查必要文件
    person_mat = osp.join(anno_dir, 'Person.mat')
    train_mat = osp.join(anno_dir, 'test', 'train_test', 'Train.mat')
    images_mat = osp.join(anno_dir, 'Images.mat')
    
    for path, name in [(person_mat, 'Person.mat'), 
                       (train_mat, 'Train.mat'),
                       (images_mat, 'Images.mat')]:
        if not osp.exists(path):
            raise FileNotFoundError(f"{name} 未找到: {path}")
    
    if not osp.exists(img_dir):
        raise FileNotFoundError(f"图像目录未找到: {img_dir}")
    
    print("加载标注文件...")
    # 加载Images.mat
    images_data = sio.loadmat(images_mat)
    images = images_data['Img'].squeeze()
    
    # 加载Person.mat
    person_data = sio.loadmat(person_mat)
    persons = person_data['Person'].squeeze()
    
    # 加载Train.mat
    train_data = sio.loadmat(train_mat)
    train_persons = train_data['Train'].squeeze()
    
    print(f"场景图像数: {len(images)}")
    print(f"总人数: {len(persons)}")
    print(f"训练集人数: {len(train_persons)}")
    
    crop_count = 0
    person_count = 0
    
    # Train.mat直接包含person结构体，不是索引
    # 处理每个训练集人物
    for idx, person in enumerate(train_persons):
        # 提取人物ID
        try:
            pid_value = person['idname']
            # 提取字符串值
            if isinstance(pid_value, np.ndarray):
                if pid_value.size == 1:
                    pid_str = str(pid_value.flat[0])
                else:
                    pid_str = str(pid_value[0])
            else:
                pid_str = str(pid_value)
            
            # 清理字符串（移除括号、引号等）
            pid_str = pid_str.strip("[]'\"")
            
            # 从 'p1234' 格式提取数字
            if pid_str.startswith('p'):
                pid = int(pid_str[1:])
            else:
                pid = int(pid_str)
        except Exception as e:
            if idx < 5:
                print(f"警告: 无法解析person ID {idx}, value={person['idname']}: {e}")
            pid = idx + 1
        
        # 获取该人物的所有出现场景
        try:
            # Train.mat中的字段名是'scene'（单数）
            if 'scene' in person.dtype.names:
                scenes = person['scene']
            elif 'scenes' in person.dtype.names:
                scenes = person['scenes']
            else:
                # 打印可用字段以便调试
                if idx < 3:
                    print(f"警告: person {pid} 可用字段: {person.dtype.names}")
                continue
            
            if scenes.size == 0:
                continue
            
            # scenes通常是1x1数组，包含struct array
            if len(scenes.shape) == 2 and scenes.shape[0] == 1:
                scenes = scenes[0, 0]
        
        except Exception as e:
            if idx < 10:
                print(f"警告: 无法访问person {pid}的scene: {e}, 字段: {person.dtype.names if hasattr(person.dtype, 'names') else 'N/A'}")
            continue
        
        # 遍历所有出现场景
        # scenes是一个(1, N)形状的结构体数组，N是该人物的出现次数
        if hasattr(scenes, 'shape') and len(scenes.shape) == 2:
            num_scenes = scenes.shape[1]
        else:
            num_scenes = 1
        
        person_crops = 0
        
        for scene_idx in range(num_scenes):
            try:
                # 从(1, N)数组中提取第scene_idx个场景
                if num_scenes == 1 and len(scenes.shape) == 2:
                    scene = scenes[0, 0]
                elif len(scenes.shape) == 2:
                    scene = scenes[0, scene_idx]
                else:
                    scene = scenes[scene_idx] if hasattr(scenes, '__getitem__') else scenes
                
                # 提取图像名称
                im_name_raw = scene['imname']
                if hasattr(im_name_raw, 'flat'):
                    im_name = str(im_name_raw.flat[0])
                elif isinstance(im_name_raw, np.ndarray):
                    im_name = str(im_name_raw[0]) if len(im_name_raw) > 0 else str(im_name_raw)
                else:
                    im_name = str(im_name_raw)
                
                # idlocate可能包含多个边界框（同一图像中多次出现）
                # idlocate: [[xmin, ymin, width, height], ...] (MATLAB 1-based索引)
                idlocates = scene['idlocate']
                
                # 确保是numpy数组
                if not isinstance(idlocates, np.ndarray):
                    idlocates = np.array(idlocates)
                
                # idlocates可能是多维的，需要reshape
                if idlocates.ndim == 1:
                    idlocates = idlocates.reshape(1, -1)
                elif idlocates.ndim > 2:
                    idlocates = idlocates.reshape(-1, 4)
                
                # 处理每个边界框
                for box_idx, idlocate in enumerate(idlocates):
                    try:
                        if len(idlocate) < 4:
                            continue
                        
                        # 提取坐标
                        xmin = int(idlocate[0])
                        ymin = int(idlocate[1])
                        width = int(idlocate[2])
                        height = int(idlocate[3])
                        
                        if width <= 0 or height <= 0:
                            continue
                        
                        # 加载图像
                        img_path = osp.join(img_dir, im_name)
                        if not osp.exists(img_path):
                            if idx < 5:
                                print(f"警告: 图像不存在 {img_path}")
                            continue
                        
                        img = Image.open(img_path).convert('RGB')
                        img_width, img_height = img.size
                        
                        # MATLAB使用1-based索引，转换为0-based
                        xmin = max(0, xmin - 1)
                        ymin = max(0, ymin - 1)
                        xmax = min(img_width, xmin + width)
                        ymax = min(img_height, ymin + height)
                        
                        # 跳过太小的框
                        if xmax - xmin < 10 or ymax - ymin < 10:
                            continue
                        
                        # 裁剪人物
                        person_crop = img.crop((xmin, ymin, xmax, ymax))
                        
                        # 保存格式: {pid}_c{camera}_{imgidx}.jpg
                        # 使用伪相机ID (1-10)，因为数据集没有相机信息
                        camera = (crop_count % 10) + 1
                        crop_name = f"{pid:05d}_c{camera}_{crop_count:06d}.jpg"
                        save_path = osp.join(output_dir, crop_name)
                        
                        person_crop.save(save_path)
                        crop_count += 1
                        person_crops += 1
                        
                        if crop_count % 1000 == 0:
                            print(f"已处理 {crop_count} 张裁剪图像...")
                    
                    except Exception as box_e:
                        if idx < 5:
                            print(f"警告: 处理person {pid} scene {scene_idx} box {box_idx}时出错: {box_e}")
                        continue
            
            except Exception as e:
                if idx < 10:
                    print(f"警告: 处理person {pid} scene {scene_idx}时出错: {e}")
                continue
        
        if person_crops > 0:
            person_count += 1
        
        if (idx + 1) % 500 == 0:
            print(f"已处理 {idx + 1}/{len(train_persons)} 个人物, 提取 {crop_count} 张裁剪图像")
    
    print(f"\n完成!")
    print(f"  处理人数: {person_count}")
    print(f"  提取裁剪图像数: {crop_count}")
    print(f"  保存位置: {output_dir}")
    
    return crop_count


def main():
    parser = argparse.ArgumentParser(description='CUHK-SYSU数据集预处理')
    parser.add_argument('--data_dir', type=str, 
                        default='data/cuhk-sysu',
                        help='CUHK-SYSU数据集根目录')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录 (默认: data_dir/processed/bounding_box_train)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CUHK-SYSU 数据集预处理")
    print("=" * 60)
    print(f"数据集目录: {args.data_dir}")
    
    if not osp.exists(args.data_dir):
        print(f"错误: 数据集目录不存在: {args.data_dir}")
        return
    
    extract_person_crops(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
