"""
OBWX 数据集类和数据加载
所有模型共享此文件中的数据增强策略

增强策略说明（古文字安全版）：
  - 无水平翻转：古文字具有方向性
  - 旋转 ±5°（30% 概率），旋转填充白色背景
  - 亮度/对比度抖动 ±10%（30% 概率）
  - 训练阶段应用 ImageNet 归一化
  - 支持 DDP 分布式训练（DistributedSampler）
"""

import os
import glob
import json
import logging
import platform
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def is_distributed():
    """判断是否处于分布式环境"""
    return dist.is_available() and dist.is_initialized()


def get_rank():
    """获取当前进程的 rank"""
    if is_distributed():
        return dist.get_rank()
    return 0


def get_world_size():
    """获取分布式总进程数"""
    if is_distributed():
        return dist.get_world_size()
    return 1


def worker_init_fn(worker_id):
    """DataLoader worker 随机种子固定"""
    import random
    import numpy as np
    base_seed = 42
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)


class OBWXDataset(Dataset):
    def __init__(self, root, split, class_to_idx, transform=None, image_extensions=None, image_size=224):
        self.root = root
        self.split = split
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.image_size = image_size
        
        if image_extensions is None:
            self.image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        else:
            self.image_extensions = image_extensions
        
        self.samples = self._load_samples_optimized()
        logger.info(f"{self.split}: loaded {len(self.samples)} samples, {len(set(c for _, c in self.samples))} classes")
    
    def _load_samples_optimized(self):
        """优化版本：单次遍历目录，减少 glob 调用"""
        samples = []
        split_dir = os.path.join(self.root, self.split)
        if not os.path.exists(split_dir):
            logger.warning(f"Split directory {split_dir} does not exist")
            return samples
        
        for class_name in os.listdir(split_dir):
            class_path = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            if class_name not in self.class_to_idx:
                logger.warning(f"Class '{class_name}' in {self.split} not in class_to_idx, skipping")
                continue
            
            class_idx = self.class_to_idx[class_name]
            for fname in os.listdir(class_path):
                ext = os.path.splitext(fname)[1]
                if ext.lower() in ['.jpg', '.jpeg', '.png']:
                    fpath = os.path.join(class_path, fname)
                    if os.path.getsize(fpath) > 0:
                        samples.append((fpath, class_idx))
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """跳过损坏图片，返回有效样本"""
        if idx >= len(self.samples):
            raise RuntimeError("No valid samples left after skipping corrupt images.")
        
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            img = np.array(img)
            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]
            return img, label
        except Exception as e:
            logger.warning(f"Corrupt image: {img_path} (error: {e}), skipping to next index")
            new_idx = (idx + 1) % len(self.samples)
            return self.__getitem__(new_idx)


def get_transform(train=True, image_size=224, ancient_cfg=None,
                  gray_norm=False, resize_mode="resize"):
    """
    获取数据变换

    默认路径（与历史行为一致）：
        训练：Resize → 随机旋转 ±5°（30%）→ 亮度/对比度抖动 ±10%（30%）→ 无翻转 → 归一化
        验证：Resize → 归一化

    增强路径（config.augmentation.ancient.enabled=true，推荐）：
        见 data/ancient_augment.py —— 弹性形变、网格畸变、形态学笔画粗细、
        CoarseDropout 残损、模糊/锐化/噪声等一整套古文字专用扰动。

    Args:
        ancient_cfg: config['augmentation']['ancient']，非空时走增强路径
        gray_norm:   三通道用相同的 mean/std 归一化（需与 maxvit_v2 的 gray_stem 配套）。
                     预处理后图片本质是灰度图（preprocess.py 把灰度复制成 3 通道），
                     用 ImageNet 三通道均值会给灰度图染上随墨色变化的伪彩色。
        resize_mode: "resize"（等比拉伸）| "pad_crop"（保持长宽比后白底裁切）
    """
    # ---- 增强路径 ----
    if ancient_cfg:
        from .ancient_augment import build_ancient_transform, build_val_transform
        if train:
            return build_ancient_transform(image_size, ancient_cfg, gray_norm, resize_mode)
        return build_val_transform(image_size, gray_norm, resize_mode)

    # ---- 默认路径 ----
    if gray_norm:
        # ImageNet 三通道统计量的通道维平均：三通道同值 => 不产生伪彩色
        mean = [(0.485 + 0.456 + 0.406) / 3.0] * 3
        std = [(0.229 + 0.224 + 0.225) / 3.0] * 3
    else:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    normalize = A.Normalize(mean=mean, std=std)

    if train:
        augmentations = [
            A.Resize(image_size, image_size),
            A.Rotate(limit=5, p=0.3, fill=255, border_mode=A.cv2.BORDER_CONSTANT),
            A.RandomBrightnessContrast(
                brightness_limit=0.1,
                contrast_limit=0.1,
                p=0.3
            ),
        ]
        # 可选增强（模拟拓片污渍），默认注释
        # augmentations.extend([
        #     A.GaussNoise(var_limit=(3.0, 12.0), p=0.2),
        #     A.CoarseDropout(max_holes=3, max_height=8, max_width=8, fill_value=255, p=0.2)
        # ])
        augmentations.extend([normalize, ToTensorV2()])
        return A.Compose(augmentations)
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            normalize,
            ToTensorV2()
        ])


def get_dataloaders(config, rank=None, world_size=None, image_size=None):
    """
    创建训练、验证、测试 DataLoader
    完整支持 DDP 分布式训练

    Args:
        config: 配置字典
        rank: 当前进程 rank（分布式时由外部传入）
        world_size: 总进程数（分布式时由外部传入）
        image_size: 可选，覆盖 config 中的统一 image_size。
                    用于同一 benchmark 内混合 224 / 384 等不同输入分辨率的模型
                    （如 MaxViT-V2-384），避免为 384 主干喂 224 图而静默降质。

    Returns:
        train_loader, val_loader, test_loader, num_classes
    """
    processed_root = config['data']['processed_root']
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']
    pin_memory = config['training']['pin_memory'] and torch.cuda.is_available()
    image_size = int(image_size or config['augmentation']['train']['image_size'])
    image_extensions = config.get('image_extensions', None)

    # 古文字增强 / 灰度归一化 / 尺寸模式（均由 config.yaml 控制，缺省时保持历史行为）
    aug_cfg = config.get('augmentation', {})
    ancient_cfg = aug_cfg.get('ancient', None)
    gray_norm = aug_cfg.get('gray_norm', False)
    resize_mode = aug_cfg.get('resize_mode', 'resize')
    if ancient_cfg:
        logger.info("🧪 使用古文字专用增强 (data/ancient_augment.py)")
    if gray_norm:
        logger.info("🎨 使用三通道同值归一化 (gray_norm=true)")

    # 强制检查 class_mapping.json 存在
    mapping_path = os.path.join(processed_root, "class_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(
            f"Missing class mapping file {mapping_path}. "
            "Please run the preprocessing script first to generate the dataset."
        )
    
    with open(mapping_path, 'r') as f:
        class_mapping = json.load(f)
    class_to_idx = class_mapping["class_to_idx"]
    num_classes = len(class_to_idx)
    
    # Windows 平台兼容
    if platform.system() == "Windows":
        num_workers = 0
        logger.info("Windows detected: setting num_workers=0 to avoid multiprocessing issues.")
    
    # 创建变换
    train_transform = get_transform(train=True, image_size=image_size,
                                    ancient_cfg=ancient_cfg, gray_norm=gray_norm,
                                    resize_mode=resize_mode)
    val_transform = get_transform(train=False, image_size=image_size,
                                  ancient_cfg=ancient_cfg, gray_norm=gray_norm,
                                  resize_mode=resize_mode)
    test_transform = get_transform(train=False, image_size=image_size,
                                   ancient_cfg=ancient_cfg, gray_norm=gray_norm,
                                   resize_mode=resize_mode)
    
    # 创建数据集
    train_dataset = OBWXDataset(
        processed_root, "train", class_to_idx, train_transform, image_extensions, image_size
    )
    val_dataset = OBWXDataset(
        processed_root, "val", class_to_idx, val_transform, image_extensions, image_size
    )
    test_dataset = OBWXDataset(
        processed_root, "test", class_to_idx, test_transform, image_extensions, image_size
    )
    
    # ===== DDP 分布式采样器 =====
    is_dist = is_distributed()
    
    if is_dist:
        if rank is None or world_size is None:
            raise ValueError("DDP mode requires rank and world_size to be provided.")
        
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=42
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False, seed=42
        )
        test_sampler = DistributedSampler(
            test_dataset, num_replicas=world_size, rank=rank, shuffle=False, seed=42
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, sampler=val_sampler,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, sampler=test_sampler,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
        logger.info(f"DDP mode: rank={rank}, world_size={world_size}, batch_size={batch_size}")
    else:
        # 单卡模式
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
    
    if get_rank() == 0:
        print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)} | Classes: {num_classes}")
    
    return train_loader, val_loader, test_loader, num_classes


def get_test_dataloader(config, batch_size=None, rank=None, world_size=None, image_size=None):
    """
    单独获取测试集 DataLoader，避免加载训练/验证数据

    Args:
        image_size: 可选，覆盖 config 中的统一 image_size（同 get_dataloaders）。
    """
    processed_root = config['data']['processed_root']
    if batch_size is None:
        batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']
    pin_memory = config['training']['pin_memory'] and torch.cuda.is_available()
    image_size = int(image_size or config['augmentation']['train']['image_size'])
    image_extensions = config.get('image_extensions', None)
    aug_cfg = config.get('augmentation', {})
    gray_norm = aug_cfg.get('gray_norm', False)
    resize_mode = aug_cfg.get('resize_mode', 'resize')

    mapping_path = os.path.join(processed_root, "class_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Missing class mapping file {mapping_path}")
    with open(mapping_path, 'r') as f:
        class_to_idx = json.load(f)["class_to_idx"]
    num_classes = len(class_to_idx)
    
    if platform.system() == "Windows":
        num_workers = 0
    
    test_transform = get_transform(train=False, image_size=image_size,
                                   ancient_cfg=aug_cfg.get('ancient', None),
                                   gray_norm=gray_norm, resize_mode=resize_mode)
    test_dataset = OBWXDataset(
        processed_root, "test", class_to_idx, test_transform, image_extensions, image_size
    )
    
    is_dist = is_distributed()
    if is_dist:
        if rank is None or world_size is None:
            raise ValueError("DDP mode requires rank and world_size to be provided.")
        sampler = DistributedSampler(
            test_dataset, num_replicas=world_size, rank=rank, shuffle=False, seed=42
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
    else:
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            worker_init_fn=worker_init_fn
        )
    
    return test_loader, num_classes