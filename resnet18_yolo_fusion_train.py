import argparse
import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm


def configure_logging(verbosity: int) -> None:
    level = logging.DEBUG if verbosity > 0 else logging.INFO
    logging.basicConfig(level=level, format='%(asctime)s %(levelname)s: %(message)s', stream=sys.stdout)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def index_frames(frames_root: str) -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    root = Path(frames_root)
    for class_dir in sorted(root.glob('*')):
        if not class_dir.is_dir():
            continue
        videos = [str(p) for p in sorted(class_dir.glob('*')) if p.is_dir()]
        if videos:
            mapping[class_dir.name] = videos
    return mapping


def build_class_to_id(mapping: Dict[str, List[str]]) -> Dict[str, int]:
    classes = sorted(mapping.keys())
    return {c: i for i, c in enumerate(classes)}


class FusionFrameDataset(Dataset):
    def __init__(self, video_dirs: List[str], label: int, transform: Optional[T.Compose], frames_per_video: int, stride: int, yolo_root: Optional[str]):
        self.samples: List[Tuple[str, int]] = []
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.stride = max(1, stride)
        self.yolo_root = yolo_root
        self.video_dir_to_yolo: Dict[str, Optional[np.ndarray]] = {}
        self.video_dir_to_framelist: Dict[str, List[Path]] = {}
        for vd in video_dirs:
            frames = sorted(Path(vd).glob('frame_*.jpg'))
            if not frames:
                continue
            subset = frames[::self.stride]
            if self.frames_per_video > 0:
                subset = subset[: self.frames_per_video]
            self.video_dir_to_framelist[vd] = subset
            if self.yolo_root is not None:
                class_name = Path(vd).parent.name
                video_id = Path(vd).name
                ypath = Path(self.yolo_root) / class_name / f"{video_id}.npy"
                if ypath.exists():
                    try:
                        arr = np.load(str(ypath))
                    except Exception as e:  # pragma: no cover
                        logging.warning("Failed to load YOLO features for %s: %s", vd, e)
                        arr = None
                else:
                    arr = None
                self.video_dir_to_yolo[vd] = arr
            for fp in subset:
                self.samples.append((str(fp), label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import cv2
        path, label = self.samples[idx]
        vd = str(Path(path).parent)
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            img = self.transform(img)

        yvec = None
        if self.yolo_root is not None:
            arr = self.video_dir_to_yolo.get(vd)
            framelist = self.video_dir_to_framelist.get(vd)
            if arr is not None and framelist is not None and len(framelist) > 0:
                # Ordinal alignment: find index of this frame within the subset framelist
                try:
                    idx_in_subset = framelist.index(Path(path))
                except ValueError:
                    idx_in_subset = None
                if idx_in_subset is not None and idx_in_subset < arr.shape[0]:
                    yvec = arr[idx_in_subset]
                else:
                    yvec = np.zeros((arr.shape[1],), dtype=np.float32)
        return img, (yvec.astype(np.float32) if yvec is not None else None), label


class _ConcatDataset(Dataset):
    def __init__(self, datasets: List[Dataset]):
        self.datasets = datasets
        self.cum_sizes: List[int] = []
        total = 0
        for d in self.datasets:
            total += len(d)
            self.cum_sizes.append(total)

    def __len__(self) -> int:
        return self.cum_sizes[-1] if self.cum_sizes else 0

    def __getitem__(self, idx: int):
        if not self.datasets:
            raise IndexError("Empty dataset")
        lo, hi = 0, len(self.cum_sizes) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if idx < self.cum_sizes[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        dataset_idx = lo
        prev_cum = self.cum_sizes[dataset_idx - 1] if dataset_idx > 0 else 0
        sample_idx = idx - prev_cum
        return self.datasets[dataset_idx][sample_idx]


def build_datasets(mapping: Dict[str, List[str]], class_to_id: Dict[str, int], transform_train: T.Compose, transform_val: T.Compose, frames_per_video: int, stride: int, yolo_root: Optional[str], val_split: float):
    train_dirs: List[Tuple[str, int]] = []
    val_dirs: List[Tuple[str, int]] = []
    for class_name, dirs in mapping.items():
        label = class_to_id[class_name]
        random.shuffle(dirs)
        split = int(len(dirs) * (1.0 - val_split))
        train_dirs.extend([(d, label) for d in dirs[:split]])
        val_dirs.extend([(d, label) for d in dirs[split:]])
    # Build datasets per label
    train_datasets: List[Dataset] = []
    val_datasets: List[Dataset] = []
    for label, dirs in _group_by_label(train_dirs).items():
        train_datasets.append(FusionFrameDataset(dirs, label, transform_train, frames_per_video, stride, yolo_root))
    for label, dirs in _group_by_label(val_dirs).items():
        val_datasets.append(FusionFrameDataset(dirs, label, transform_val, frames_per_video, stride, yolo_root))
    return _ConcatDataset(train_datasets), _ConcatDataset(val_datasets)


def _group_by_label(pairs: List[Tuple[str, int]]) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    for d, label in pairs:
        out.setdefault(label, []).append(d)
    return out


class ResNet18WithYOLO(nn.Module):
    def __init__(self, num_classes: int, yolo_dim: Optional[int]):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.backbone_out = base.fc.in_features
        self.yolo_dim = yolo_dim or 0
        in_dim = self.backbone_out + (self.yolo_dim if self.yolo_dim else 0)
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor, yolo_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        f = self.backbone(x).squeeze(-1).squeeze(-1)
        if self.yolo_dim and yolo_vec is not None:
            f = torch.cat([f, yolo_vec], dim=1)
        return self.fc(f)


def collate_with_yolo(yolo_dim: Optional[int]):
    def _collate(batch):
        imgs, yvecs, labels = [], [], []
        for img, yv, lab in batch:
            imgs.append(img)
            labels.append(lab)
            if yolo_dim:
                if yv is None:
                    yvecs.append(np.zeros((yolo_dim,), dtype=np.float32))
                else:
                    yvecs.append(yv)
        imgs = torch.stack(imgs)
        labels = torch.tensor(labels, dtype=torch.long)
        if yolo_dim:
            yvecs = torch.from_numpy(np.stack(yvecs, 0)).float()
            return imgs, labels, yvecs
        return imgs, labels, None
    return _collate


@dataclass
class TrainConfig:
    frames_root: str
    yolo_features_root: Optional[str]
    output_dir: str
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    seed: int
    frames_per_video: int
    stride: int
    val_split: float
    num_workers: int


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    mapping = index_frames(cfg.frames_root)
    if not mapping:
        raise RuntimeError(f"No frame directories found in {cfg.frames_root}")
    class_to_id = build_class_to_id(mapping)
    num_classes = len(class_to_id)

    transform_train = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform_val = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Peek YOLO dim if provided
    yolo_dim: Optional[int] = None
    if cfg.yolo_features_root is not None:
        # read any one .npy
        candidate = None
        for class_name, video_dirs in mapping.items():
            for vd in video_dirs:
                ypath = Path(cfg.yolo_features_root) / class_name / f"{Path(vd).name}.npy"
                if ypath.exists():
                    candidate = str(ypath)
                    break
            if candidate:
                break
        if candidate:
            arr = np.load(candidate)
            yolo_dim = int(arr.shape[1]) if arr.ndim == 2 else None
            logging.info("Using YOLO fusion with feature dim=%s", yolo_dim)
        else:
            logging.warning("No YOLO .npy files found under %s; proceeding without fusion.", cfg.yolo_features_root)
            cfg.yolo_features_root = None

    train_ds, val_ds = build_datasets(
        mapping=mapping,
        class_to_id=class_to_id,
        transform_train=transform_train,
        transform_val=transform_val,
        frames_per_video=cfg.frames_per_video,
        stride=cfg.stride,
        yolo_root=cfg.yolo_features_root,
        val_split=cfg.val_split,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_with_yolo(yolo_dim))
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_with_yolo(yolo_dim))

    model = ResNet18WithYOLO(num_classes=num_classes, yolo_dim=yolo_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    os.makedirs(cfg.output_dir, exist_ok=True)
    id_to_class = {v: k for k, v in class_to_id.items()}
    with open(os.path.join(cfg.output_dir, 'class_mapping.json'), 'w') as f:
        json.dump(id_to_class, f, indent=2)

    best_val_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}")
        for batch in pbar:
            images, labels, yvecs = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            yvecs = yvecs.to(device, non_blocking=True) if yvecs is not None else None

            optimizer.zero_grad(set_to_none=True)
            logits = model(images, yvecs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)
            pbar.set_postfix({
                'loss': f"{running_loss / max(1, running_total):.4f}",
                'acc': f"{running_correct / max(1, running_total):.4f}",
            })

        # Val
        model.eval()
        total = 0
        correct = 0
        all_preds: List[int] = []
        all_labels: List[int] = []
        with torch.no_grad():
            for images, labels, yvecs in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                yvecs = yvecs.to(device, non_blocking=True) if yvecs is not None else None
                logits = model(images, yvecs)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
        val_acc = correct / max(1, total)
        logging.info("Val Acc: %.4f", val_acc)
        cm = confusion_matrix(all_labels, all_preds)
        np.savetxt(os.path.join(cfg.output_dir, f'fusion_confusion_epoch_{epoch}.csv'), cm, fmt='%d', delimiter=',')

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(cfg.output_dir, 'resnet18_yolo_fusion_best.pth')
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(), 'val_acc': val_acc, 'class_to_id': class_to_id, 'yolo_dim': yolo_dim}, best_path)
            logging.info("Saved new best model to %s (acc=%.4f)", best_path, val_acc)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description='Train ResNet18 with YOLO vector fusion (early fusion)')
    parser.add_argument('--frames_root', type=str, default='/home/student/Desktop/frames')
    parser.add_argument('--yolo_features_root', type=str, default='/home/student/Desktop/yolo_features')
    parser.add_argument('--output_dir', type=str, default='/home/student/Desktop/r18_fusion_out')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--frames_per_video', type=int, default=32)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--val_split', type=float, default=0.2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('-v', '--verbose', action='count', default=0)
    args = parser.parse_args()
    configure_logging(args.verbose)
    return TrainConfig(
        frames_root=args.frames_root,
        yolo_features_root=args.yolo_features_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        frames_per_video=args.frames_per_video,
        stride=args.stride,
        val_split=args.val_split,
        num_workers=args.num_workers,
    )


def main() -> None:
    cfg = parse_args()
    train(cfg)


if __name__ == '__main__':
    main()


