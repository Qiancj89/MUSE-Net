import os
import cv2
import numpy as np
import nibabel as nib
import shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm

DATASET_DIR = "ChangzhouEryuan"
OUTPUT_DIR = "Center_A"

DIRS = {
    'long_img': 'long_original',
    'long_mask': 'long_mask',
    'short_img': 'short_original',
    'short_mask': 'short_mask'
}

TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2

TARGET_SIZE = 512

def create_dir_structure(base_dir, splits, subdirs):
    for split in splits:
        for subdir in subdirs:
            os.makedirs(os.path.join(base_dir, split, subdir), exist_ok=True)

def auto_crop_roi(img, mask):
    x1 = 206
    y1 = 69
    x2 = 816
    y2 = 700
    
    cropped_img = img[y1:y2, x1:x2]
    cropped_mask = mask[y1:y2, x1:x2]
    
    return cropped_img, cropped_mask

def resize_and_pad(img, target_size=512, is_mask=False):
    h, w = img.shape[:2]
    
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
    
    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left
    
    if len(img.shape) == 3 and not is_mask:
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    else:
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        
    return padded

def process_and_save(file_base_name, split_name):
    long_img_path = os.path.join(DATASET_DIR, DIRS['long_img'], f"{file_base_name}.jpg")
    long_mask_path = os.path.join(DATASET_DIR, DIRS['long_mask'], f"{file_base_name}.nii.gz")
    short_img_path = os.path.join(DATASET_DIR, DIRS['short_img'], f"{file_base_name}.jpg")
    short_mask_path = os.path.join(DATASET_DIR, DIRS['short_mask'], f"{file_base_name}.nii.gz")
    
    long_img = cv2.imread(long_img_path)
    short_img = cv2.imread(short_img_path)

    nii_img = nib.load(long_mask_path)
    m_data = np.squeeze(nii_img.get_fdata())
    if m_data.ndim >= 3: 
        m_data = m_data[:, :, 0]
    long_mask = m_data.T.astype(np.uint8)

    nii_img = nib.load(short_mask_path)
    m_data = np.squeeze(nii_img.get_fdata())
    if m_data.ndim >= 3: 
        m_data = m_data[:, :, 0]
    short_mask = m_data.T.astype(np.uint8)
    
    if long_mask.ndim > 2:
        long_mask = np.squeeze(long_mask)
    if short_mask.ndim > 2:
        short_mask = np.squeeze(short_mask)
        
    long_img_cropped, long_mask_cropped = auto_crop_roi(long_img, long_mask)
    short_img_cropped, short_mask_cropped = auto_crop_roi(short_img, short_mask)
        
    long_img_proc = resize_and_pad(long_img_cropped, TARGET_SIZE, is_mask=False)
    short_img_proc = resize_and_pad(short_img_cropped, TARGET_SIZE, is_mask=False)
    long_mask_proc = resize_and_pad(long_mask_cropped, TARGET_SIZE, is_mask=True)
    short_mask_proc = resize_and_pad(short_mask_cropped, TARGET_SIZE, is_mask=True)
    
    long_mask_proc = np.clip(long_mask_proc, 0, 1)*255
    short_mask_proc = np.clip(short_mask_proc, 0, 2)*127
    
    base_out = os.path.join(OUTPUT_DIR, split_name)
    
    cv2.imwrite(os.path.join(base_out, DIRS['long_img'], f"{file_base_name}.jpg"), long_img_proc)
    cv2.imwrite(os.path.join(base_out, DIRS['short_img'], f"{file_base_name}.jpg"), short_img_proc)
    cv2.imwrite(os.path.join(base_out, DIRS['long_mask'], f"{file_base_name}.png"), long_mask_proc)
    cv2.imwrite(os.path.join(base_out, DIRS['short_mask'], f"{file_base_name}.png"), short_mask_proc)

def main():
    long_img_dir = os.path.join(DATASET_DIR, DIRS['long_img'])
    all_files = [f for f in os.listdir(long_img_dir) if f.endswith('.jpg')]
    base_names = [os.path.splitext(f)[0] for f in all_files]
    
    if not base_names:
        print("Not found any image file, please check Dataset!")
        return

    print(f"Totally find {len(base_names)} paired samples")

    train_names, test_names = train_test_split(base_names, test_size=TEST_RATIO, random_state=42)
    val_relative_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_names, val_names = train_test_split(train_names, test_size=val_relative_ratio, random_state=42)
    
    print(f"Split results. Training set: {len(train_names)}, Validation set: {len(val_names)}, Testing set: {len(test_names)}")

    splits = ['train', 'val', 'test']
    subdirs = [DIRS['long_img'], DIRS['long_mask'], DIRS['short_img'], DIRS['short_mask']]
    create_dir_structure(OUTPUT_DIR, splits, subdirs)

    dataset_splits = {
        'train': train_names,
        'val': val_names,
        'test': test_names
    }
    
    for split_name, names in dataset_splits.items():
        print(f"Start processing {split_name} set.")
        for name in tqdm(names, desc=f"Processing {split_name}"):
            try:
                process_and_save(name, split_name)
            except Exception as e:
                print(f"\nError in processing {name}: {e}")
                
    print("Finish processing! All images are scaled and padded zeros to 512x512.")

if __name__ == "__main__":
    main()