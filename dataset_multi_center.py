import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class MultiCenterBModeDataset(Dataset):
    def __init__(self, centers_config, split='train'):
        self.split = split
        self.samples = []
        
        for config in centers_config:
            split_dir = os.path.join(config["root_dir"], split)
            img_dir = os.path.join(split_dir, 'long_original')
            mask_dir = os.path.join(split_dir, 'long_mask')
            
            if not os.path.exists(img_dir):
                print(f"[Warning] Not found center {img_dir}, skipped.")
                continue
                
            filenames = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
            for filename in filenames:
                base_name = os.path.splitext(filename)[0]
                self.samples.append({
                    "img_path": os.path.join(img_dir, filename),
                    "mask_path": os.path.join(mask_dir, f"{base_name}.png"),
                    "center_id": config["center_id"],
                    "base_name": f"C{config['center_id']}_{base_name}"
                })

        self.train_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.8),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=10, p=0.5),
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.3), 
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.2), 
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        self.val_transform = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        img = cv2.imread(sample["img_path"])
        if img is None: raise ValueError(f"Cannot read {sample['img_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
        if mask is None: raise ValueError(f"Cannot read {sample['mask_path']}")
        mask = (mask > 128).astype(np.float32)
        
        transform = self.train_transform if self.split == 'train' else self.val_transform
        augmented = transform(image=img, mask=mask)
        
        img_tensor = augmented['image']
        mask_tensor = augmented['mask'].long()
        center_id = torch.tensor(sample["center_id"], dtype=torch.long)
        
        return img_tensor, mask_tensor, center_id, sample["base_name"]

def get_multicenter_dataloader(centers_config, batch_size, split='train', num_workers=4):
    dataset = MultiCenterBModeDataset(centers_config, split)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split=='train'), num_workers=num_workers, pin_memory=True)