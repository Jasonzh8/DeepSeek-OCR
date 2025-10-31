# DeepSeek-OCR 文本压缩技术深度研究

## 📌 核心创新：上下文光学压缩（Contexts Optical Compression）

DeepSeek-OCR的核心创新不是OCR识别本身，而是**将长文本上下文压缩成图片，通过视觉token进行高效推理**。

---

## 🏗️ 一、系统架构详解

### 1.1 整体架构

```
文本 → 渲染为图片 → DeepEncoder → Vision Tokens → DeepSeek-3B-MoE → 重建文本
                     (压缩)        (64-400 tokens)      (解码)
```

### 1.2 DeepEncoder 架构（380M参数）

DeepEncoder是整个系统的核心，采用**串联双塔架构**：

```
输入图片 (例如 1024×1024)
    ↓
┌─────────────────────────────────────┐
│  SAM-base (80M参数)                 │
│  - Patch size: 16                   │
│  - 窗口注意力 (Window Attention)     │
│  - 输出: 4096 tokens (64×64)        │
│  - 低激活内存                        │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  16× 卷积压缩器                      │
│  - 2层卷积: kernel=3, stride=2      │
│  - 通道: 256 → 1024                 │
│  - 压缩比: 4096 → 256 tokens        │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  CLIP-large (300M参数)              │
│  - 全局注意力 (Global Attention)     │
│  - 输出: 256 vision tokens          │
│  - 特征维度: 2048                   │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Linear Projector                   │
│  - 2048 → 1280维                    │
│  - 投影到LLM embedding空间          │
└─────────────────────────────────────┘
    ↓
Vision Tokens (256个, 1280维)
```

**关键设计思想：**
- **SAM**：负责感知（Perception），使用窗口注意力处理大量token，激活内存可控
- **16×压缩器**：在进入密集全局注意力前大幅减少token数量
- **CLIP**：负责语义知识（Knowledge），使用全局注意力提取高层特征

---

## 🔬 二、文本压缩为图片的实现机制

### 2.1 多分辨率支持

DeepSeek-OCR支持5种分辨率模式，实现不同的压缩比：

| 模式 | 分辨率 | Vision Tokens | 压缩比范围 | 适用场景 |
|------|--------|---------------|-----------|---------|
| **Tiny** | 512×512 | 64 | 10-20× | 简短文档 |
| **Small** | 640×640 | 100 | 7-12× | 中等文档 |
| **Base** | 1024×1024 | 256 | 4-10× | 标准文档 |
| **Large** | 1280×1280 | 400 | 3-7× | 长文档 |
| **Gundam** | n×640 + 1024 | n×100+256 | 动态 | 超长文档 |

### 2.2 图片预处理流程

```python
# 核心流程（来自 image_process.py）

# 1. 动态裁剪（处理大图）
def dynamic_preprocess(image, image_size=640):
    """
    将大图分割成多个小块，实现动态分辨率
    例如：1920×1080 图片 → 3×2 个 640×640 小块
    """
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # 计算最佳分割比例（1:1, 1:2, 2:2, 2:3等）
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio)

    # 分割图片
    resized_img = image.resize((target_width, target_height))
    patches = []
    for i in range(blocks):
        patch = resized_img.crop(box)
        patches.append(patch)

    return patches, crop_ratio

# 2. 图像变换和标准化
class ImageTransform:
    def __init__(self):
        self.mean = (0.5, 0.5, 0.5)
        self.std = (0.5, 0.5, 0.5)
        self.transform = Compose([
            ToTensor(),
            Normalize(mean, std)
        ])

    def __call__(self, pil_img):
        # PIL图片 → Tensor [3, H, W]
        return self.transform(pil_img)

# 3. 全局视图处理
global_view = ImageOps.pad(image, (base_size, base_size),
                          color=(127, 127, 127))  # 灰色填充保持长宽比

# 4. Token化
num_queries = ceil((image_size // patch_size) / downsample_ratio)
# 例如：(1024 // 16) / 4 = 16
# 所以 256 vision tokens (16×16)
```

### 2.3 Vision Token计算公式

```python
# 有效token数量计算（考虑padding）
N_valid = ⌈N_actual × [1 - (max(w,h) - min(w,h)) / max(w,h)]⌉

# 例如：原图800×600，padding到1024×1024
# N_actual = 256
# N_valid = ⌈256 × [1 - (1024-600)/1024]⌉ = ⌈256 × 0.586⌉ = 150

# Gundam模式（动态分辨率）
N_gundam = n × 100 + 256
# n是local view数量（2-9个640×640块）
# 256是global view（1024×1024）
```

---

## ⚙️ 三、模型如何根据图片推理

### 3.1 推理核心流程

```python
# 来自 deepseek_ocr.py 的核心推理函数

def _pixel_values_to_embedding(pixel_values, images_crop, images_spatial_crop):
    """
    将图片像素值转换为vision embeddings

    Args:
        pixel_values: [n_image, batch, 3, H, W] - 全局视图
        images_crop: [n_image, batch, n_patches, 3, h, w] - 局部视图
        images_spatial_crop: [n_image, batch, [w_tiles, h_tiles]] - 分割信息
    """

    images_in_batch = []

    for jdx in range(n_images):
        patches = images_crop[jdx][0].to(torch.bfloat16)
        image_ori = pixel_values[jdx]
        crop_shape = images_spatial_crop[jdx][0]

        if has_patches(patches):
            # === 处理局部视图（Local Views） ===
            # 步骤1：SAM提取低级特征
            local_features_1 = sam_model(patches)
            # 输出：[n_patches, 256, 64, 64]

            # 步骤2：CLIP增强高级特征
            local_features_2 = vision_model(patches, local_features_1)
            # 输出：[n_patches, 1024, 16, 16] + cls_token

            # 步骤3：特征融合
            # 拼接CLIP特征（去掉cls）+ SAM特征展平
            local_features = torch.cat([
                local_features_2[:, 1:],  # CLIP: [n, 256, 1024]
                local_features_1.flatten(2).permute(0,2,1)  # SAM: [n, 256, 1024]
            ], dim=-1)
            # 结果：[n_patches, 256, 2048]

            # 步骤4：投影到LLM空间
            local_features = projector(local_features)
            # 结果：[n_patches, 256, 1280]

            # === 处理全局视图（Global View） ===
            global_features_1 = sam_model(image_ori)
            global_features_2 = vision_model(image_ori, global_features_1)
            global_features = torch.cat([
                global_features_2[:, 1:],
                global_features_1.flatten(2).permute(0,2,1)
            ], dim=-1)
            global_features = projector(global_features)
            # 结果：[1, 256, 1280]

            # === 重排列和添加特殊token ===
            # 将2D特征重排为序列，每行末尾添加换行符
            h = w = int(256 ** 0.5)  # 16

            # Local features重排：[h_tiles, w_tiles, h2, w2, dim] → sequence
            local_features = local_features.view(
                height_tiles, width_tiles, h, w, dim
            ).permute(0, 2, 1, 3, 4).reshape(-1, dim)

            # 每行添加换行token
            local_features = add_newline_tokens(local_features, h)

            # Global features同样处理
            global_features = add_newline_tokens(global_features, h)

            # 拼接：[local_views, global_view, separator]
            features = torch.cat([
                local_features,
                global_features,
                view_separator
            ], dim=0)

        else:
            # 只有全局视图，无裁剪
            features = process_global_only(image_ori)

        images_in_batch.append(features)

    return images_in_batch
```

### 3.2 特征提取的层次结构

```
原始图片 (1024×1024×3)
    ↓
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SAM-base 提取感知特征
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ↓
Patch Embeddings (64×64×256)
    ↓ (16× compression)
Low-level Features (16×16×256)
    ↓
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    CLIP-large 提取语义特征
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ↓
High-level Features (16×16×1024)
    ↓
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    特征融合 (Concat)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ↓
Fused Features (256×2048)
    ↓
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Linear Projection
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ↓
Vision Tokens (256×1280)
    ↓
输入到 DeepSeek-3B-MoE 解码器
```

### 3.3 解码器重建文本

```python
# DeepSeek-3B-MoE 解码器工作流程

class DeepseekOCRForCausalLM:
    def forward(self, input_ids, positions, **kwargs):
        # 1. 获取vision embeddings
        vision_embeddings = self.get_multimodal_embeddings(**kwargs)
        # 形状：List[[L_i, 1280]], L_i是第i个图片的token数

        # 2. 合并文本和图片embeddings
        inputs_embeds = self.get_input_embeddings(input_ids, vision_embeddings)
        # 将<image>位置替换为vision tokens

        # 3. DeepSeek-3B-MoE生成
        hidden_states = self.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            positions=positions
        )
        # MoE架构：64个专家，每次激活6个 + 2个共享专家
        # 570M激活参数（3B总参数）

        # 4. 计算logits生成文本
        logits = self.compute_logits(hidden_states)
        return logits

# 解码过程（简化）
fdec: R^(n×d_latent) → R^(N×d_text)
# n: vision tokens数量（64-400+）
# N: 输出文本tokens数量
# 压缩比 = N / n (7-20×)
```

---

## 📊 四、压缩比实验数据

### 4.1 Fox基准测试结果

| 文本Tokens | 64 Vision Tokens | 100 Vision Tokens |
|-----------|------------------|-------------------|
| 600-700 | 96.5% (10.5×) | 98.5% (6.7×) |
| 700-800 | 93.8% (11.8×) | 97.3% (7.5×) |
| 800-900 | 83.8% (13.2×) | 96.8% (8.5×) |
| 900-1000 | 85.9% (15.1×) | 96.8% (9.7×) |
| 1000-1100 | 79.3% (16.5×) | 91.5% (10.6×) |
| 1100-1200 | 76.4% (17.7×) | 89.8% (11.3×) |
| 1200-1300 | 59.1% (19.7×) | 87.1% (12.6×) |

**关键发现：**
- ✅ **10×压缩以内：准确率>95%，接近无损压缩**
- ⚠️ **10-15×压缩：准确率85-95%，可接受损失**
- ❌ **20×压缩：准确率~60%，显著信息丢失**

### 4.2 OmniDocBench性能

DeepSeek-OCR在实际文档解析任务上的表现：

- **Small模式**（100 tokens）：超越 GOT-OCR2.0（256 tokens）
- **Large模式**（400 tokens）：达到SOTA水平
- **Gundam模式**（<800 tokens）：超越 MinerU2.0（6000+ tokens）

---

## 🔮 五、未来应用场景

### 5.1 记忆遗忘机制（Memory Forgetting）

```
历史对话轮次：
┌──────────────────────────────────────────┐
│ 刚发生 (1小时内)                          │
│ 文本形式：完整token序列                   │
│ 清晰度：Crystal Clear                    │
└──────────────────────────────────────────┘
        ↓ 时间推移
┌──────────────────────────────────────────┐
│ 1天前                                    │
│ 压缩：渲染为1024×1024图片 → 256 tokens   │
│ 清晰度：Clear (10×压缩)                  │
└──────────────────────────────────────────┘
        ↓ 时间推移
┌──────────────────────────────────────────┐
│ 1周前                                    │
│ 压缩：降采样为640×640 → 100 tokens       │
│ 清晰度：Blurry (20×压缩)                 │
└──────────────────────────────────────────┘
        ↓ 时间推移
┌──────────────────────────────────────────┐
│ 1个月前                                  │
│ 压缩：降采样为512×512 → 64 tokens        │
│ 清晰度：Very Blurry (30×压缩)            │
└──────────────────────────────────────────┘
        ↓ 时间推移
┌──────────────────────────────────────────┐
│ 1年前                                    │
│ 丢弃或极度压缩                            │
│ 清晰度：Almost Gone                      │
└──────────────────────────────────────────┘
```

### 5.2 超长上下文处理

```
256K上下文窗口优化：
- 最近10轮对话：文本形式（~10K tokens）
- 10-50轮前：10×压缩（~5K vision tokens）
- 50-100轮前：20×压缩（~2.5K vision tokens）
- 总计：~17.5K tokens（相比原256K节省93%）
```

---

## 💡 六、核心技术洞察

### 6.1 为什么有效？

1. **视觉信息密度高**：
   - 一张1024×1024图片 = 3×1024×1024 = 3M像素信息
   - 压缩到256 vision tokens = 256×1280 = 328K参数
   - 但能表示1000+ text tokens

2. **双塔架构互补**：
   - SAM捕获细粒度细节（笔画、边缘）
   - CLIP提取语义信息（字符、单词）
   - 融合后实现感知+理解

3. **渐进式压缩**：
   - 窗口注意力处理大量token（低成本）
   - 卷积压缩减少token数量
   - 全局注意力提取精华（高质量）

### 6.2 限制与挑战

1. **压缩比边界**：超过20×显著损失信息
2. **分辨率依赖**：长文本模糊会降低准确率
3. **计算开销**：编码阶段需要SAM+CLIP双模型推理

---

## 📚 七、参考代码位置

| 功能 | 文件路径 |
|------|---------|
| DeepEncoder核心 | `deepseek_ocr.py:288-292` |
| 图片预处理 | `image_process.py:45-83` |
| Vision推理 | `deepseek_ocr.py:364-467` |
| Token化 | `image_process.py:330-499` |
| 16×压缩器 | `build_linear.py:7-156` |

---

**总结**：DeepSeek-OCR通过"文本→图片→Vision Tokens"的压缩路径，在10×压缩比内实现了近乎无损的信息保留，为长上下文处理和记忆机制提供了全新的技术方向。
