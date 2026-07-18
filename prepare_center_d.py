import os
import re
import tarfile
import tempfile
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from tqdm import tqdm

SOURCE_DIR = Path(r"D:\plaque\OriginalData\ChangzhouYiyuan")

TARGET_ROOT = Path(r"D:\plaque\Center_D\test")

TARGET_SIZE = (512, 512)

def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, image):
    path = Path(path)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError(f"Could not encode image for {path}")
    buf.tofile(str(path))


def extract_nii_from_tar(tar_path: Path, tmp_dir: Path) -> Path:
    with tarfile.open(tar_path, "r") as tar:
        members = [m for m in tar.getmembers() if m.name.lower().endswith(".nii.gz")]
        if not members:
            raise FileNotFoundError(f"No NIfTI file in {tar_path}")
        tar.extract(members[0], path=tmp_dir)
        return tmp_dir / members[0].name


def load_raw_mask_from_tar(tar_path: Path):
    with tempfile.TemporaryDirectory() as td:
        nii_path = extract_nii_from_tar(tar_path, Path(td))
        arr = np.asanyarray(nib.load(str(nii_path)).dataobj)
        
    arr = np.squeeze(arr)
    if arr.ndim > 2:
        arr = arr[..., 0]
    arr = np.asarray(arr)
    
    arr = arr.T 
    return arr


def letterbox_resize(img, target_size=(512, 512), is_mask=False):
    h, w = img.shape[:2]
    target_h, target_w = target_size
    
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    
    top = (target_h - new_h) // 2
    bottom = target_h - new_h - top
    left = (target_w - new_w) // 2
    right = target_w - new_w - left
    
    if img.ndim == 2:
        canvas = np.zeros((target_h, target_w), dtype=img.dtype)
        canvas[top:top+new_h, left:left+new_w] = resized_img
    else:
        c = img.shape[2]
        canvas = np.zeros((target_h, target_w, c), dtype=img.dtype)
        canvas[top:top+new_h, left:left+new_w, :] = resized_img
        
    return canvas


def normalize_mask_for_long(mask):
    return (mask > 0).astype(np.uint8) * 255


def normalize_mask_for_short(mask):
    vals = sorted([v for v in np.unique(mask) if v != 0])
    out = np.zeros(mask.shape, dtype=np.uint8)
    if len(vals) == 1:
        out[mask == vals[0]] = 255
    elif len(vals) >= 2:
        areas = [(v, int(np.sum(mask == v))) for v in vals]
        areas = sorted(areas, key=lambda x: x[1])
        lumen_val = areas[0][0]     
        plaque_val = areas[-1][0]   
        out[mask == lumen_val] = 128
        out[mask == plaque_val] = 255
    return out


def get_view_suffix(name):
    is_long = "长轴" in name or "長軸" in name
    is_short = "短轴" in name or "短軸" in name
    is_left = "左" in name
    is_right = "右" in name
    
    if is_long:
        if is_left: return "LL", "long"
        if is_right: return "RL", "long"
        return "long", "long" 
    elif is_short:
        if is_left: return "LS", "short"
        if is_right: return "RS", "short"
        return "short", "short" 
        
    return None, None


def remove_chinese_chars(text):
    cleaned = re.sub(r'[\u4e00-\u9fa5]', '', text)
    cleaned = re.sub(r'[- _]+', '_', cleaned)
    return cleaned.strip('_')


# ================= 主流程 =================
def main():
    if not SOURCE_DIR.exists():
        print(f"[Error] Not found source data root: {SOURCE_DIR}")
        return

    dirs_to_create = ["long_original", "long_mask", "short_original", "short_mask"]
    for d in dirs_to_create:
        (TARGET_ROOT / d).mkdir(parents=True, exist_ok=True)

    print(f"Input root: {TARGET_ROOT}")
    print(f"Target size: {TARGET_SIZE}")

    patient_dirs = sorted([p for p in SOURCE_DIR.iterdir() if p.is_dir()])
    
    count_long = 0
    count_short = 0

    for patient_dir in tqdm(patient_dirs, desc="Processing"):
        image_files = [p for p in patient_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
        
        clean_patient_id = remove_chinese_chars(patient_dir.name)
        if not clean_patient_id:
            clean_patient_id = "Patient" 

        for img_path in image_files:
            stem = img_path.stem
            
            suffix, axis_type = get_view_suffix(stem)
            if not suffix:
                continue
            
            label_candidates = list(patient_dir.glob(f"{stem}_*_Label.tar"))
            if not label_candidates:
                continue
            
            image = imread_unicode(img_path)
            if image is None:
                continue

            try:
                raw_mask = load_raw_mask_from_tar(label_candidates[0])
            except Exception as e:
                print(f"\n[Warning] Failure in analyze {label_candidates[0]}: {e}")
                continue
                
            image_padded = letterbox_resize(image, target_size=TARGET_SIZE, is_mask=False)
            mask_padded = letterbox_resize(raw_mask, target_size=TARGET_SIZE, is_mask=True)
            
            clean_stem = remove_chinese_chars(stem)
            
            if clean_stem:
                out_base = f"{clean_patient_id}_{clean_stem}_{suffix}"
            else:
                out_base = f"{clean_patient_id}_{suffix}"
            
            if axis_type == "long":
                mask_norm = normalize_mask_for_long(mask_padded)
                imwrite_unicode(TARGET_ROOT / "long_original" / f"{out_base}.jpg", image_padded)
                imwrite_unicode(TARGET_ROOT / "long_mask" / f"{out_base}.png", mask_norm)
                count_long += 1
                
            elif axis_type == "short":
                mask_norm = normalize_mask_for_short(mask_padded)
                imwrite_unicode(TARGET_ROOT / "short_original" / f"{out_base}.jpg", image_padded)
                imwrite_unicode(TARGET_ROOT / "short_mask" / f"{out_base}.png", mask_norm)
                count_short += 1

    print("\n[Finish processing]")
    print(f"Successfully process and import gray images:")
    print(f"Long axis (including LL, RL): {count_long} paired")
    print(f"short axis (including LS, RS): {count_short} paired")
    print(f"All the files are saved to: {TARGET_ROOT}")


if __name__ == "__main__":
    main()