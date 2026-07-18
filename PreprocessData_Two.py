import os
import cv2
import numpy as np
import nibabel as nib
from sklearn.model_selection import train_test_split
from tqdm import tqdm

DATASET_DIR = "NanjingBrainhospital"
OUTPUT_DIR = "Center_B"

IMG_DIR_NAME = "train_img"
MASK_DIR_NAME = "ground_truth"

OUT_IMG_SUBDIR = "long_original"
OUT_MASK_SUBDIR = "long_mask"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2

TARGET_SIZE = 512

def create_dir_structure(base_dir, splits, subdirs):
    for split in splits:
        for subdir in subdirs:
            os.makedirs(os.path.join(base_dir, split, subdir), exist_ok=True)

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

def read_nifti_to_numpy(nii_path):
    nii_obj = nib.load(nii_path)
    data = nii_obj.get_fdata()
    
    data = np.squeeze(data)
    
    if data.ndim == 2:
        data = data.T 
    elif data.ndim >= 3:
        data = data[:, :, 0].T
        
    return data

def process_and_save(file_base_name, split_name):
    img_path = os.path.join(DATASET_DIR, IMG_DIR_NAME, f"{file_base_name}.nii.gz")
    mask_path = os.path.join(DATASET_DIR, MASK_DIR_NAME, f"{file_base_name}.nii.gz")
    
    img_data = read_nifti_to_numpy(img_path)
    mask_data = read_nifti_to_numpy(mask_path)
    
    img_min, img_max = img_data.min(), img_data.max()
    if img_max > img_min:
        img_norm = (img_data - img_min) / (img_max - img_min) * 255.0
    else:
        img_norm = img_data
    img_uint8 = img_norm.astype(np.uint8)
    
    mask_data = np.clip(mask_data, 0, 1)
    mask_uint8 = (mask_data * 255).astype(np.uint8)
    
    img_padded = resize_and_pad(img_uint8, TARGET_SIZE, is_mask=False)
    mask_padded = resize_and_pad(mask_uint8, TARGET_SIZE, is_mask=True)
    
    base_out = os.path.join(OUTPUT_DIR, split_name)
    
    cv2.imwrite(os.path.join(base_out, OUT_IMG_SUBDIR, f"{file_base_name}.jpg"), img_padded)
    cv2.imwrite(os.path.join(base_out, OUT_MASK_SUBDIR, f"{file_base_name}.png"), mask_padded)

def main():
    img_dir = os.path.join(DATASET_DIR, IMG_DIR_NAME)
    all_files = [f for f in os.listdir(img_dir) if f.endswith('.nii.gz')]
    base_names = [f.replace('.nii.gz', '') for f in all_files]
    
    if not base_names:
        print("Not found .nii.gz file, plese check!")
        return

    print(f"Totally find {len(base_names)} samples in {DATASET_DIR}.")

    train_names, test_names = train_test_split(base_names, test_size=TEST_RATIO, random_state=42)
    val_relative_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_names, val_names = train_test_split(train_names, test_size=val_relative_ratio, random_state=42)
    
    print(f"Split results. Training set: {len(train_names)}, validation set: {len(val_names)}, testing set: {len(test_names)}")

    splits = ['train', 'val', 'test']
    subdirs = [OUT_IMG_SUBDIR, OUT_MASK_SUBDIR]
    create_dir_structure(OUTPUT_DIR, splits, subdirs)

    dataset_splits = {
        'train': train_names,
        'val': val_names,
        'test': test_names
    }
    
    for split_name, names in dataset_splits.items():
        print(f"Start processing {split_name} set")
        for name in tqdm(names):
            try:
                process_and_save(name, split_name)
            except Exception as e:
                print(f"Error in processing {name}: {e}")
                
    print(f"The data processing is finished! All images are scaled and padded zeros to {TARGET_SIZE}x{TARGET_SIZE}.")

if __name__ == "__main__":
    main()