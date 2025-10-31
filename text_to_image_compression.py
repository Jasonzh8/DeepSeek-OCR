#!/usr/bin/env python3
"""
DeepSeek-OCR 文本到图片压缩实现

本文件展示如何将文本信息压缩为图片格式，用于高效的上下文存储
"""

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torchvision.transforms as T
from typing import List, Tuple, Optional
import math


class TextToImageCompressor:
    """
    文本到图片压缩器

    功能：
    1. 将文本渲染成图片
    2. 应用不同的压缩策略（分辨率、裁剪）
    3. 标准化处理以适配模型输入
    """

    def __init__(
        self,
        image_size: int = 1024,
        base_size: int = 1024,
        patch_size: int = 16,
        downsample_ratio: int = 4,
        mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    ):
        """
        Args:
            image_size: 目标图片分辨率 (512/640/1024/1280)
            base_size: 基础分辨率（用于全局视图）
            patch_size: 图片分割patch大小
            downsample_ratio: 下采样比率
            mean, std: 图像标准化参数
        """
        self.image_size = image_size
        self.base_size = base_size
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        self.mean = mean
        self.std = std

        # 图像变换pipeline
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])

    def render_text_to_image(
        self,
        text: str,
        width: int = 1920,
        height: int = 1080,
        font_size: int = 24,
        line_spacing: int = 10,
        padding: int = 50,
        font_path: Optional[str] = None
    ) -> Image.Image:
        """
        将文本渲染为图片

        这是压缩的第一步：文本 → 图片

        Args:
            text: 要渲染的文本
            width, height: 画布大小
            font_size: 字体大小
            line_spacing: 行间距
            padding: 边距
            font_path: 字体文件路径

        Returns:
            PIL.Image: 渲染后的图片
        """
        # 创建白色背景
        image = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(image)

        # 加载字体
        try:
            if font_path:
                font = ImageFont.truetype(font_path, font_size)
            else:
                # 尝试加载默认字体
                font = ImageFont.load_default()
        except:
            font = ImageFont.load_default()

        # 文本换行处理
        lines = []
        words = text.split()
        current_line = []
        current_width = 0
        max_width = width - 2 * padding

        for word in words:
            # 计算单词宽度
            word_bbox = draw.textbbox((0, 0), word + ' ', font=font)
            word_width = word_bbox[2] - word_bbox[0]

            if current_width + word_width <= max_width:
                current_line.append(word)
                current_width += word_width
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
                current_width = word_width

        if current_line:
            lines.append(' '.join(current_line))

        # 绘制文本
        y_position = padding
        for line in lines:
            draw.text((padding, y_position), line, fill='black', font=font)
            y_position += font_size + line_spacing

        return image

    def calculate_compression_ratio(
        self,
        text: str,
        tokenizer: Optional[any] = None
    ) -> dict:
        """
        计算文本压缩比

        Args:
            text: 原始文本
            tokenizer: 分词器（可选）

        Returns:
            dict: 包含压缩比信息
        """
        # 计算文本tokens（假设中英文混合，平均2字符=1token）
        if tokenizer:
            text_tokens = len(tokenizer.encode(text))
        else:
            # 简单估计
            text_tokens = len(text) // 2

        # 计算vision tokens
        num_queries = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)
        vision_tokens = num_queries * num_queries + 1  # +1 for separator

        compression_ratio = text_tokens / vision_tokens

        return {
            'text_tokens': text_tokens,
            'vision_tokens': vision_tokens,
            'compression_ratio': compression_ratio,
            'resolution': f'{self.base_size}×{self.base_size}',
            'efficiency': 'Excellent' if compression_ratio >= 10 else 'Good' if compression_ratio >= 7 else 'Fair'
        }

    def dynamic_preprocess(
        self,
        image: Image.Image,
        min_crops: int = 1,
        max_crops: int = 9,
    ) -> Tuple[List[Image.Image], Tuple[int, int]]:
        """
        动态预处理：将大图分割成多个小块

        这是Gundam模式的核心 - 实现动态分辨率

        Args:
            image: 输入图片
            min_crops: 最小分割数
            max_crops: 最大分割数

        Returns:
            (patches, crop_ratio): 分割后的图片列表和分割比例
        """
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height

        # 计算所有可能的分割比例
        target_ratios = set(
            (i, j) for n in range(min_crops, max_crops + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= max_crops and i * j >= min_crops
        )
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        # 找到最接近的长宽比
        best_ratio = self._find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height
        )

        # 计算目标尺寸
        target_width = self.image_size * best_ratio[0]
        target_height = self.image_size * best_ratio[1]
        blocks = best_ratio[0] * best_ratio[1]

        # 调整图片大小
        resized_img = image.resize((target_width, target_height))
        processed_images = []

        # 分割图片
        for i in range(blocks):
            box = (
                (i % (target_width // self.image_size)) * self.image_size,
                (i // (target_width // self.image_size)) * self.image_size,
                ((i % (target_width // self.image_size)) + 1) * self.image_size,
                ((i // (target_width // self.image_size)) + 1) * self.image_size
            )
            split_img = resized_img.crop(box)
            processed_images.append(split_img)

        return processed_images, best_ratio

    def _find_closest_aspect_ratio(
        self,
        aspect_ratio: float,
        target_ratios: set,
        width: int,
        height: int
    ) -> Tuple[int, int]:
        """寻找最接近的长宽比"""
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height

        for ratio in target_ratios:
            target_aspect = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect)

            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * self.image_size * self.image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio

        return best_ratio

    def compress_text(
        self,
        text: str,
        mode: str = 'base',
        cropping: bool = True
    ) -> dict:
        """
        完整的文本压缩流程

        Args:
            text: 输入文本
            mode: 压缩模式 ('tiny'=512, 'small'=640, 'base'=1024, 'large'=1280)
            cropping: 是否使用动态裁剪

        Returns:
            dict: 包含压缩后的图片tensors和元信息
        """
        # 设置分辨率
        resolution_map = {
            'tiny': 512,
            'small': 640,
            'base': 1024,
            'large': 1280
        }
        self.base_size = resolution_map.get(mode, 1024)

        # 1. 渲染文本为图片
        print(f"[Step 1] 渲染文本为图片 (分辨率: {self.base_size}×{self.base_size})")
        rendered_image = self.render_text_to_image(text)

        # 2. 动态预处理
        patches = []
        crop_ratio = (1, 1)

        if rendered_image.size[0] > 640 or rendered_image.size[1] > 640:
            if cropping:
                print(f"[Step 2] 动态裁剪大图...")
                patches, crop_ratio = self.dynamic_preprocess(rendered_image)
                print(f"  分割比例: {crop_ratio[0]}×{crop_ratio[1]} = {len(patches)} 块")

        # 3. 处理全局视图
        print(f"[Step 3] 处理全局视图...")
        if self.base_size <= 640 and not cropping:
            global_view = rendered_image.resize((self.base_size, self.base_size))
        else:
            # Padding保持长宽比
            global_view = ImageOps.pad(
                rendered_image,
                (self.base_size, self.base_size),
                color=tuple(int(x * 255) for x in self.mean)
            )

        # 4. 转换为tensor
        global_tensor = self.transform(global_view)
        patch_tensors = [self.transform(p) for p in patches] if patches else []

        # 5. 计算vision tokens数量
        num_queries = math.ceil((self.base_size // self.patch_size) / self.downsample_ratio)
        global_tokens = num_queries * (num_queries + 1) + 1  # +1 for newline per row, +1 for separator

        if patches:
            num_queries_patch = math.ceil((self.image_size // self.patch_size) / self.downsample_ratio)
            local_tokens = crop_ratio[0] * crop_ratio[1] * num_queries_patch * (num_queries_patch + 1)
            total_tokens = global_tokens + local_tokens
        else:
            total_tokens = global_tokens

        print(f"[Step 4] 压缩完成!")
        print(f"  全局视图tokens: {global_tokens}")
        if patches:
            print(f"  局部视图tokens: {local_tokens}")
        print(f"  总vision tokens: {total_tokens}")

        return {
            'global_view': global_tensor.unsqueeze(0),  # [1, 3, H, W]
            'local_views': torch.stack(patch_tensors) if patch_tensors else None,  # [N, 3, h, w]
            'crop_ratio': crop_ratio,
            'num_vision_tokens': total_tokens,
            'mode': mode,
            'resolution': self.base_size
        }


# ====================
# 示例用法
# ====================

if __name__ == "__main__":
    # 初始化压缩器
    compressor = TextToImageCompressor(image_size=640, base_size=1024)

    # 测试文本
    test_text = """
    DeepSeek-OCR is a novel approach to context compression using optical 2D mapping.
    The key innovation is compressing long text contexts into images, which are then
    processed by vision tokens for efficient inference. This technique achieves 10×
    compression ratios with 97% accuracy, opening new possibilities for long-context
    processing in large language models.

    The architecture consists of two main components:
    1. DeepEncoder (380M params): SAM-base + CLIP-large + 16× compressor
    2. DeepSeek-3B-MoE (570M active params): Decoder for text reconstruction

    Experimental results show that the model can effectively decode text tokens
    exceeding 10 times the quantity from a small number of vision tokens.
    """

    print("="*60)
    print("DeepSeek-OCR 文本压缩演示")
    print("="*60)

    # 计算压缩比
    print("\n【压缩比分析】")
    stats = compressor.calculate_compression_ratio(test_text)
    print(f"原始文本tokens: {stats['text_tokens']}")
    print(f"压缩后vision tokens: {stats['vision_tokens']}")
    print(f"压缩比: {stats['compression_ratio']:.2f}×")
    print(f"效率评级: {stats['efficiency']}")

    # 执行压缩
    print("\n【执行压缩】")
    result = compressor.compress_text(
        test_text,
        mode='base',  # 1024×1024
        cropping=True
    )

    print(f"\n【压缩结果】")
    print(f"模式: {result['mode']}")
    print(f"分辨率: {result['resolution']}×{result['resolution']}")
    print(f"全局视图shape: {result['global_view'].shape}")
    if result['local_views'] is not None:
        print(f"局部视图shape: {result['local_views'].shape}")
        print(f"分割比例: {result['crop_ratio']}")
    print(f"总vision tokens: {result['num_vision_tokens']}")

    print("\n" + "="*60)
    print("压缩完成! 可以输入到DeepEncoder进行推理")
    print("="*60)
