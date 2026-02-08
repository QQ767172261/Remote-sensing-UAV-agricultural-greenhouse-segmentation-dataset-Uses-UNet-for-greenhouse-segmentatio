遥感无人机农业大棚分割数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a87202d7b9f2434e88b3c750c9eb8452.png)

数据集包括1510张1024x1024尺寸大小的亚米级卫星图片的农业大棚数据集，该数据集可用于农业大棚提取任务。
裁剪为512x512大小后共计6040张
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/02ade28ecb884718a1bf599c0c607793.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f6cca877f25347a5bf68db7dedf544c4.png)

---

### 🌿 农业大棚遥感数据集 信息表

| **项目** | **详细信息** |
|---------|-------------|
| **数据集名称** | 农业大棚遥感数据集（Greenhouse Detection Dataset） |
| **任务类型** | 遥感图像语义分割 / 目标检测 / 实例分割 |
| **数据来源** | 亚米级卫星遥感影像（空间分辨率 < 1米） |
| **原始图像数量** | **1,510 张** |
| **原始图像尺寸** | **1024 × 1024 像素** |
| **裁剪后图像数量** | **6,040 张** |
| **裁剪后图像尺寸** | **512 × 512 像素** |
| **空间分辨率** | 亚米级（典型为 0.5m ~ 0.8m/像素） |
| **应用场景** | 农业大棚提取、智慧农业监测、土地利用分类、遥感AI建模 |
| **是否包含标注** | ✅ 是（默认提供掩膜标签，用于分割任务） |
| **标注格式** | 掩膜图像（Mask）—— 二值图（0/1），1 表示大棚区域 |
| **数据用途** | 可用于监督学习中的图像分割或检测任务 |

---

### 📊 数据集构成与处理流程

| **处理阶段** | **图像数量** | **图像尺寸** | **说明** |
|--------------|---------------|----------------|----------|
| **原始图像（未裁剪）** | 1,510 张 | 1024 × 1024 | 原始高分辨率卫星图像，覆盖多个农业园区 |
| **裁剪后图像（标准输入）** | 6,040 张 | 512 × 512 | 滑动窗口或中心裁剪生成，用于深度学习训练 |
| **裁剪策略** | 重叠或非重叠裁剪 | 步长通常为 512 或更小（如 256） | 若含重叠，可提升边缘大棚识别精度 |

> ✅ 注：每张原始图像平均裁剪出约 **4 张**（1024÷512=2，2×2=4），1510 × 4 = 6040，表明为**无重叠均匀裁剪**。

---

语义分割任务数据集，原始图像为 1510 张 `1024×1024` 亚米级分辨率图像，裁剪为 `512×512` 后得到 **6040 张图像 + 对应掩膜（mask）**，使用 **U-Net** 进行大棚提取（二分类分割：大棚 vs 背景）。

---

## ✅ 一、任务说明

- **任务类型**：语义分割（Semantic Segmentation）
- **输入**：RGB 卫星/无人机图像（512×512）
- **输出**：二值分割掩膜（0: 背景, 1: 农业大棚）
- **模型**：U-Net（经典且高效的医学/遥感分割模型）
- **框架**：PyTorch + torchvision + segmentation_models_pytorch

---

## ✅ 二、数据集结构

```
greenhouse_dataset/
├── images/           # 原始图像（6040张）
│   ├── img_0001.png
│   ├── img_0002.png
│   └── ...
├── masks/            # 分割标签（二值图，单通道或三通道）
│   ├── mask_0001.png
│   ├── mask_0002.png
│   └── ...
└── data.yaml         # 数据配置文件（可选）
```

> 📌 掩膜要求：
> - 值为 0（背景）和 255（大棚）
> - 可为单通道灰度图（`.png`），训练时需归一化到 `[0, 1]`
> - 图像与掩膜文件名一一对应

---

## ✅ 三、环境准备（推荐 Anaconda）

```bash
# 创建虚拟环境
conda create -n greenhouse_seg python=3.9
conda activate greenhouse_seg

# 安装 PyTorch（根据你的 CUDA 版本）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install numpy opencv-python matplotlib scikit-image tqdm albumentations

# 安装分割专用库（推荐）
pip install segmentation-models-pytorch  # 支持 U-Net、DeepLabV3+ 等
pip install pytorch-lightning            # 可选：简化训练流程
```

---

## ✅ 四、数据划分脚本（8:1:1）

```python
# split_data.py
import os
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

def split_dataset(image_dir, mask_dir, output_dir, val_ratio=0.1, test_ratio=0.1):
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    output_dir = Path(output_dir)

    # 获取所有图像文件
    images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    masks = [f.replace('img', 'mask') for f in images]  # 假设命名规则一致

    # 检查文件是否存在
    valid_pairs = [(img, msk) for img, msk in zip(images, masks)
                   if (image_dir / img).exists() and (mask_dir / msk).exists()]

    print(f"✅ 找到 {len(valid_pairs)} 个有效图像-掩膜对")

    # 划分：train + (val + test)
    train_files, val_test_files = train_test_split(
        valid_pairs, test_size=(val_ratio + test_ratio), random_state=42
    )

    # 再划分 val 和 test
    val_files, test_files = train_test_split(
        val_test_files, test_size=test_ratio/(val_ratio + test_ratio), random_state=42
    )

    # 创建目录
    for split in ['train', 'val', 'test']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'masks' / split).mkdir(parents=True, exist_ok=True)

    def copy_files(file_list, split):
        for img_name, mask_name in file_list:
            shutil.copy(image_dir / img_name, output_dir / 'images' / split / img_name)
            shutil.copy(mask_dir / mask_name, output_dir / 'masks' / split / mask_name)

    copy_files(train_files, 'train')
    copy_files(val_files, 'val')
    copy_files(test_files, 'test')

    print(f"✅ 划分完成：训练集 {len(train_files)}，验证集 {len(val_files)}，测试集 {len(test_files)}")

# 使用
import shutil
split_dataset(
    image_dir='greenhouse_dataset/images',
    mask_dir='greenhouse_dataset/masks',
    output_dir='greenhouse_dataset/split'
)
```

---

## ✅ 五、U-Net 模型定义（使用 `segmentation_models_pytorch`）

```python
# model.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def build_unet(in_channels=3, num_classes=1):
    """
    构建 U-Net 模型
    num_classes=1 for binary segmentation (sigmoid output)
    """
    model = smp.Unet(
        encoder_name="resnet34",        # 可选: 'resnet50', 'efficientnet-b0'
        encoder_weights="imagenet",     # 使用ImageNet预训练权重
        in_channels=in_channels,
        classes=num_classes,
        activation=None                  # 输出原始logits
    )
    return model
```

---

## ✅ 六、数据加载器（DataLoader）

```python
# dataset.py
import os
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class GreenhouseDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        mask_name = img_name.replace('img', 'mask')  # 根据实际命名调整

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # 读取图像和掩膜
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 128).astype(np.float32)  # 转为 0/1

        # 数据增强
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask

# 数据增强
def get_transforms(img_size=512):
    return {
        'train': A.Compose([
            A.Resize(img_size, img_size),
            A.RandomRotate90(),
            A.Flip(),
            A.RandomBrightnessContrast(p=0.2),
            A.HueSaturationValue(p=0.2),
            A.GaussNoise(p=0.1),
            ToTensorV2(),
        ]),
        'val': A.Compose([
            A.Resize(img_size, img_size),
            ToTensorV2(),
        ])
    }
```

---

## ✅ 七、完整训练代码

```python
# train.py
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import build_unet
from dataset import GreenhouseDataset, get_transforms

# 参数设置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 100
IMG_SIZE = 512
LR = 1e-4
BATCH_SIZE = 16
NUM_WORKERS = 8

# 数据路径
DATA_DIR = 'greenhouse_dataset/split'
TRAIN_IMG_DIR = os.path.join(DATA_DIR, 'images/train')
TRAIN_MASK_DIR = os.path.join(DATA_DIR, 'masks/train')
VAL_IMG_DIR = os.path.join(DATA_DIR, 'images/val')
VAL_MASK_DIR = os.path.join(DATA_DIR, 'masks/val')

# 数据加载器
transforms = get_transforms(IMG_SIZE)
train_dataset = GreenhouseDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transforms['train'])
val_dataset = GreenhouseDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transforms['val'])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# 模型
model = build_unet(in_channels=3, num_classes=1).to(DEVICE)

# 损失函数和优化器
criterion = nn.BCEWithLogitsLoss()  # 二分类分割
optimizer = Adam(model.parameters(), lr=LR)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5, verbose=True)

# 训练循环
best_loss = float('inf')
train_losses, val_losses = [], []

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        images = images.to(DEVICE, dtype=torch.float32)
        masks = masks.to(DEVICE, dtype=torch.float32).unsqueeze(1)  # (B, H, W) -> (B, 1, H, W)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # 验证
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
            images = images.to(DEVICE, dtype=torch.float32)
            masks = masks.to(DEVICE, dtype=torch.float32).unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()

    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # 学习率调度
    scheduler.step(val_loss)

    # 保存最佳模型
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), 'best_unet_greenhouse.pth')
        print(f"✅ Best model saved at epoch {epoch+1}")

# 保存最终模型
torch.save(model.state_dict(), 'final_unet_greenhouse.pth')

# 绘制损失曲线
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_curve.png')
plt.show()

print("✅ 训练完成！")
```

---

## ✅ 八、推理与可视化代码

```python
# infer.py
import torch
import cv2
import numpy as np
from model import build_unet
from dataset import get_transforms

def predict_image(model, image_path, device='cuda'):
    model.eval()
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = get_transforms()['val']
    augmented = transform(image=image_rgb)
    input_tensor = augmented['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.sigmoid(output).cpu().numpy()[0, 0]
        pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255

    # 叠加掩膜
    overlay = image.copy()
    overlay[pred_mask == 255] = [0, 0, 255]  # 红色
    blended = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)

    return blended, pred_mask

# 使用
model = build_unet(num_classes=1)
model.load_state_dict(torch.load('best_unet_greenhouse.pth'))
model.to('cuda')

result, mask = predict_image(model, 'test_image.png')
cv2.imwrite('prediction.png', result)
```

---

## ✅ 九、模型导出（ONNX）

```python
# export_onnx.py
dummy_input = torch.randn(1, 3, 512, 512).to('cuda')
torch.onnx.export(
    model,
    dummy_input,
    "unet_greenhouse.onnx",
    export_params=True,
    opset_version=13,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
)
print("✅ ONNX 模型导出完成")
```

---

