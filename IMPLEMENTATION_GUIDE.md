# DeepSeek-OCR 实现指南

## 📋 项目概述

本项目提供了DeepSeek-OCR文本压缩技术的详细研究分析和实现代码，帮助理解如何：
1. **将文本压缩为图片** - 实现7-20×的上下文压缩
2. **从图片推理文本** - 使用DeepEncoder和MoE解码器重建文本

---

## 📂 文件结构

```
DeepSeek-OCR/
├── RESEARCH_ANALYSIS.md           # 📚 深度技术分析文档
├── IMPLEMENTATION_GUIDE.md        # 📖 本文件 - 实现指南
├── text_to_image_compression.py   # 🔧 文本→图片压缩实现
├── image_inference_decoder.py     # 🧠 图片→文本推理实现
├── DeepSeek_OCR_paper.pdf         # 📄 原始论文
└── DeepSeek-OCR-master/           # 🏗️ 官方代码
    ├── DeepSeek-OCR-vllm/         # vLLM推理代码
    └── DeepSeek-OCR-hf/           # HuggingFace代码
```

---

## 🚀 快速开始

### 1. 环境配置

```bash
# 创建conda环境
conda create -n deepseek-ocr python=3.12 -y
conda activate deepseek-ocr

# 安装依赖
pip install torch==2.6.0 torchvision==0.21.0
pip install transformers pillow
```

### 2. 文本压缩示例

```python
from text_to_image_compression import TextToImageCompressor

# 初始化压缩器
compressor = TextToImageCompressor(
    image_size=640,      # Local view分辨率
    base_size=1024       # Global view分辨率
)

# 测试文本
text = """
DeepSeek-OCR achieves 10× compression with 97% accuracy.
This opens new possibilities for long-context processing.
"""

# 执行压缩
result = compressor.compress_text(
    text,
    mode='base',      # 'tiny' | 'small' | 'base' | 'large'
    cropping=True     # 启用动态裁剪
)

print(f"Vision tokens: {result['num_vision_tokens']}")
print(f"Global view shape: {result['global_view'].shape}")
# 输出: Vision tokens: 257
#      Global view shape: torch.Size([1, 3, 1024, 1024])
```

### 3. 图片推理示例

```python
from image_inference_decoder import DeepEncoder, SimpleMoEDecoder, inference_pipeline
import torch

# 初始化模型
encoder = DeepEncoder(image_size=1024, output_dim=1280)
decoder = SimpleMoEDecoder(hidden_dim=2048, num_layers=12)

# 准备压缩图片
compressed_image = {
    'global_view': torch.randn(1, 3, 1024, 1024),
    'local_views': None,
    'crop_ratio': None
}

# 执行推理
result = inference_pipeline(
    compressed_image,
    encoder,
    decoder,
    prompt="<image>\n",
    max_new_tokens=512
)
```

---

## 🔬 核心技术详解

### 架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    文本压缩为图片                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
    文本 → 渲染 → 图片 (1024×1024×3)
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                     DeepEncoder                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  SAM-base (80M)                                     │   │
│  │  - Patch Embedding: 1024/16 × 1024/16 = 4096 patches│  │
│  │  - Window Attention: 低激活内存                      │   │
│  │  - 输出: [B, 4096, 256]                             │   │
│  └─────────────────────────────────────────────────────┘   │
│                            ↓                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  16× 卷积压缩器                                      │   │
│  │  - Conv1: 256→512, stride=2                        │   │
│  │  - Conv2: 512→1024, stride=2                       │   │
│  │  - 输出: [B, 256, 1024] (压缩16倍)                  │   │
│  └─────────────────────────────────────────────────────┘   │
│                            ↓                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  CLIP-large (300M)                                  │   │
│  │  - Global Attention: 提取语义特征                    │   │
│  │  - 输出: [B, 257, 1024] (包含CLS)                   │   │
│  └─────────────────────────────────────────────────────┘   │
│                            ↓                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  特征融合 & 投影                                     │   │
│  │  - Concat: CLIP(1024) + SAM(1024) → 2048          │   │
│  │  - Linear: 2048 → 1280                            │   │
│  │  - 输出: [B, 256, 1280] vision tokens             │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│               DeepSeek-3B-MoE 解码器                         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  12× MoE Transformer Layers                        │   │
│  │  - 64个专家，每次激活6个                            │   │
│  │  - 2个共享专家                                      │   │
│  │  - 570M激活参数 (3B总参数)                         │   │
│  └─────────────────────────────────────────────────────┘   │
│                            ↓                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  LM Head                                           │   │
│  │  - 输出: [B, L, vocab_size]                        │   │
│  │  - 自回归生成重建文本                               │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↓
                   重建的文本输出
```

---

## 📊 压缩性能分析

### 不同分辨率的压缩比

| 模式 | 分辨率 | Vision Tokens | 适用文本Tokens | 压缩比 | 准确率 |
|------|--------|---------------|---------------|--------|-------|
| Tiny | 512×512 | 64 | 600-700 | 10.5× | 96.5% |
| Small | 640×640 | 100 | 700-800 | 7.5× | 97.3% |
| Base | 1024×1024 | 256 | 1000-1200 | 4-5× | >95% |
| Large | 1280×1280 | 400 | 1500-2000 | 4-5× | >95% |
| Gundam | 动态 | n×100+256 | 3000+ | 动态 | >90% |

### 压缩效率边界

```python
# 计算压缩比示例
from text_to_image_compression import TextToImageCompressor

compressor = TextToImageCompressor(base_size=1024)
stats = compressor.calculate_compression_ratio(your_text)

print(f"压缩比: {stats['compression_ratio']:.2f}×")
print(f"效率评级: {stats['efficiency']}")

# 输出示例：
# 压缩比: 9.77×
# 效率评级: Excellent
```

**关键发现：**
- ✅ **<10×**: 近乎无损，准确率>95%
- ⚠️ **10-15×**: 轻度损失，准确率85-95%
- ❌ **>20×**: 显著损失，准确率<70%

---

## 💡 应用场景

### 1. 长上下文压缩

```python
"""
场景：256K token上下文窗口优化

传统方法：
- 256K tokens × 2 bytes = 512KB 内存
- 注意力计算: O(256K²) = 65B operations

DeepSeek-OCR方法：
- 最近对话: 文本形式 (~10K tokens)
- 历史对话: 压缩为图片
  - 10-50轮前: 10× 压缩 → 5K vision tokens
  - 50-100轮前: 20× 压缩 → 2.5K vision tokens
- 总计: 17.5K tokens (节省93%内存)
- 注意力: O(17.5K²) = 306M operations (减少99.5%)
"""

def compress_history_with_forgetting(dialogue_history, current_turn):
    compressed_context = []

    for idx, dialogue in enumerate(dialogue_history):
        age = current_turn - idx  # 对话年龄

        if age <= 10:
            # 最近10轮：保持文本
            compressed_context.append(dialogue)
        elif age <= 50:
            # 10-50轮：10×压缩
            img = compressor.compress_text(dialogue, mode='small')
            compressed_context.append(img)
        elif age <= 100:
            # 50-100轮：20×压缩
            img = compressor.compress_text(dialogue, mode='tiny')
            compressed_context.append(img)
        # 更老的对话：丢弃

    return compressed_context
```

### 2. 记忆遗忘机制

```python
"""
模拟人类记忆遗忘曲线：

时间    │ 存储形式      │ 分辨率  │ 清晰度      │ 压缩比
────────┼──────────────┼─────────┼────────────┼────────
刚发生  │ 文本tokens   │ -       │ Crystal    │ 1×
1小时   │ 1024×1024图  │ Base    │ Very Clear │ 4×
1天     │ 640×640图    │ Small   │ Clear      │ 10×
1周     │ 512×512图    │ Tiny    │ Blurry     │ 20×
1月     │ 丢弃/摘要    │ -       │ Vague      │ ∞
"""

class MemoryWithForgetting:
    def __init__(self):
        self.compressor = TextToImageCompressor()

    def store_memory(self, event, timestamp):
        age = now() - timestamp

        if age < 3600:  # 1小时内
            return event  # 文本形式

        elif age < 86400:  # 1天内
            return self.compressor.compress_text(event, mode='base')

        elif age < 604800:  # 1周内
            return self.compressor.compress_text(event, mode='small')

        elif age < 2592000:  # 1月内
            return self.compressor.compress_text(event, mode='tiny')

        else:
            return None  # 遗忘
```

### 3. 文档解析加速

```python
"""
场景：批量PDF文档处理

传统OCR Pipeline:
1. 检测 → 识别 → 后处理
2. 每页~6000 tokens
3. 处理速度: ~10 pages/min

DeepSeek-OCR:
1. 端到端识别
2. 每页~256 vision tokens (23×压缩)
3. 处理速度: 200K+ pages/day (单A100)
"""

from deepseek_ocr_official import process_document

# 官方接口（简化）
results = process_document(
    pdf_path="document.pdf",
    mode="base",           # 256 tokens/page
    output_format="markdown"
)

# 性能对比：
# MinerU2.0: 6000+ tokens/page
# DeepSeek-OCR: 256 tokens/page (23×更快)
```

---

## 🔧 代码实现细节

### 文本压缩关键代码

```python
# text_to_image_compression.py 核心函数

class TextToImageCompressor:
    def compress_text(self, text, mode='base', cropping=True):
        """
        完整压缩流程
        """
        # 1. 文本 → 图片
        rendered_image = self.render_text_to_image(text)

        # 2. 动态裁剪（处理大图）
        if cropping and image_is_large(rendered_image):
            patches, crop_ratio = self.dynamic_preprocess(rendered_image)
        else:
            patches = []
            crop_ratio = (1, 1)

        # 3. 全局视图处理（padding保持长宽比）
        global_view = ImageOps.pad(
            rendered_image,
            (self.base_size, self.base_size),
            color=(127, 127, 127)
        )

        # 4. 转换为tensor并标准化
        global_tensor = self.transform(global_view)  # [3, H, W]
        patch_tensors = [self.transform(p) for p in patches]

        # 5. 计算vision tokens数量
        num_queries = ceil((self.base_size // 16) / 4)
        total_tokens = num_queries * (num_queries + 1) + 1

        return {
            'global_view': global_tensor.unsqueeze(0),
            'local_views': torch.stack(patch_tensors) if patches else None,
            'num_vision_tokens': total_tokens
        }
```

### 图片推理关键代码

```python
# image_inference_decoder.py 核心函数

class DeepEncoder(nn.Module):
    def forward(self, pixel_values):
        """
        图片 → Vision Tokens

        流程：
        SAM → 压缩 → CLIP → 融合 → 投影
        """
        # Step 1: SAM提取低级特征
        sam_features = self.sam_model(pixel_values)
        # [B, H*W, 256]

        # Step 2: 16×压缩
        compressed = self.compressor(sam_features, H, W)
        # [B, H/4*W/4, 1024]

        # Step 3: CLIP提取高级特征
        clip_features = self.vision_model(pixel_values, compressed)
        # [B, N+1, 1024] (包含CLS)

        # Step 4: 特征融合
        fused = torch.cat([
            clip_features[:, 1:, :],  # 去CLS
            compressed
        ], dim=-1)
        # [B, N, 2048]

        # Step 5: 投影到LLM空间
        vision_tokens = self.projector(fused)
        # [B, N, 1280]

        # Step 6: 添加2D结构（换行符）
        vision_tokens = self.add_2d_structure(vision_tokens)

        return vision_tokens
```

---

## 📖 使用官方代码

### vLLM推理（推荐）

```python
from vllm import LLM, SamplingParams
from PIL import Image

# 创建模型实例
llm = LLM(
    model="deepseek-ai/DeepSeek-OCR",
    enable_prefix_caching=False,
    mm_processor_cache_gb=0
)

# 准备输入
image = Image.open("document.png").convert("RGB")
prompt = "<image>\n<|grounding|>Convert the document to markdown."

# 推理
sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=8192
)

output = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}},
    sampling_params
)

print(output[0].outputs[0].text)
```

### HuggingFace推理

```python
from transformers import AutoModel, AutoTokenizer
import torch

# 加载模型
model_name = 'deepseek-ai/DeepSeek-OCR'
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    _attn_implementation='flash_attention_2',
    trust_remote_code=True
).eval().cuda().to(torch.bfloat16)

# 推理
prompt = "<image>\n<|grounding|>Convert the document to markdown."
result = model.infer(
    tokenizer,
    prompt=prompt,
    image_file='document.jpg',
    base_size=1024,
    image_size=640,
    crop_mode=True
)
```

---

## 🎯 性能基准

### OmniDocBench结果

| 模型 | Vision Tokens | Overall ED | English ED | Chinese ED |
|------|---------------|-----------|-----------|-----------|
| MinerU2.0 | 6790 | 0.133 | 0.045 | 0.238 |
| DeepSeek-OCR (Small) | 100 | 0.221 | 0.142 | 0.284 |
| DeepSeek-OCR (Base) | 256 | 0.137 | 0.054 | 0.24 |
| DeepSeek-OCR (Large) | 400 | 0.138 | 0.054 | 0.208 |
| DeepSeek-OCR (Gundam) | 795 | **0.127** | **0.043** | **0.181** |

**结论：**
- Base模式（256 tokens）达到MinerU2.0性能，tokens减少96%
- Gundam模式（795 tokens）超越MinerU2.0，tokens减少88%

---

## ⚠️ 限制与挑战

1. **压缩比边界**：超过20×会有显著信息丢失
2. **计算开销**：编码阶段需要SAM+CLIP双模型推理
3. **分辨率依赖**：长文本在低分辨率下会模糊
4. **渲染质量**：文本渲染字体、布局影响识别准确率

---

## 📚 参考资料

- **论文**: DeepSeek_OCR_paper.pdf
- **arXiv**: https://arxiv.org/abs/2510.18234
- **GitHub**: https://github.com/deepseek-ai/DeepSeek-OCR
- **HuggingFace**: https://huggingface.co/deepseek-ai/DeepSeek-OCR

---

## 🤝 贡献

欢迎提交Issue和PR！

---

## 📄 License

本项目遵循MIT License
