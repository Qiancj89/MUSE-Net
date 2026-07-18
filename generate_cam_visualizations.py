import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from SOTA_Models import get_sota_model
from inference_sota_models import TestLongDataset, TestShortDataset

class UniversalSegmentationCAM:
    def __init__(self, model_branch):
        self.model_branch = model_branch
        self.feature_maps = None
        self.gradients = None
        self.handlers = []
        self._register_hooks()

    def _register_hooks(self):
        if hasattr(self.model_branch, 'segmentation_head'):
            target_layer = self.model_branch.segmentation_head[0]
        else:
            target_layer = self.model_branch # Fallback

        def forward_hook(module, input, output):
            self.feature_maps = input[0].detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_input[0].detach()

        self.handlers.append(target_layer.register_forward_hook(forward_hook))
        self.handlers.append(target_layer.register_full_backward_hook(backward_hook))

    def generate_cam(self, input_tensor, center_id=None, is_long=True, target_class=1):
        self.model_branch.zero_grad()
        
        if is_long:
            try:
                output = self.model_branch(input_tensor, center_id)
            except TypeError:
                output = self.model_branch(input_tensor)
        else:
            output = self.model_branch(input_tensor)
            
        logits = output[0] if isinstance(output, tuple) else output

        if is_long:
            prob = torch.sigmoid(logits)
            target_mask = (prob > 0.5).float()
            score = (logits * target_mask).sum()
        else:
            prob = F.softmax(logits, dim=1)
            target_mask = (torch.argmax(prob, dim=1) == target_class).float().unsqueeze(1)
            score = (logits[:, target_class, :, :] * target_mask.squeeze(1)).sum()

        if score.item() == 0:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32)

        score.backward(retain_graph=True)

        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.feature_maps, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        cam_max = np.max(cam)
        if cam_max > 0:
            cam = cam / cam_max
            
        return cam

    def remove_hooks(self):
        for h in self.handlers:
            h.remove()

def overlay_cam_on_image(img_bgr, cam_mask, colormap=cv2.COLORMAP_JET, alpha=0.5):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_mask), colormap)
    overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap, alpha, 0)
    return overlay

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BASE_DIR = os.path.join(PROJECT_ROOT, "Multicenter_Dual_Refined", "Cleaned_MultiCenter_Data_Refined")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Explainability_Visualizations")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    sota_models_to_evaluate = ['unet', 'unet++', 'attention_unet', 'nnunet_proxy', 'transunet', 'swinunet']
    centers = ['Center_A', 'Center_B', 'Center_C', 'Center_D']

    inv_norm = A.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], 
                           std=[1/0.229, 1/0.224, 1/0.225], max_pixel_value=1.0)

    for model_name in sota_models_to_evaluate:
        print(f"\nModel: {model_name.upper()}")
        
        pth_path = os.path.join(PROJECT_ROOT, "SOTA_Benchmark", model_name, "Fold_1", "best_model.pth")
        
        if not os.path.exists(pth_path):
            print(f"[Warning] Not found the weights of {model_name} Fold_1, skipped.")
            continue

        model = get_sota_model(model_name).to(device)
        model.load_state_dict(torch.load(pth_path, map_location=device))
        model.eval()

        cam_extractor_L = UniversalSegmentationCAM(model.long_net)
        cam_extractor_S = UniversalSegmentationCAM(model.short_net)

        for center_name in centers:
            center_path = os.path.join(BASE_DIR, center_name)
            if not os.path.exists(os.path.join(center_path, 'test')): continue
            
            print(f"Generating the heatmaps in {center_name}")
            
            save_dir_L = os.path.join(OUTPUT_DIR, model_name.upper(), center_name, "Long_Axis")
            save_dir_S = os.path.join(OUTPUT_DIR, model_name.upper(), center_name, "Short_Axis")
            os.makedirs(save_dir_L, exist_ok=True)
            os.makedirs(save_dir_S, exist_ok=True)

            long_ds = TestLongDataset(center_name, center_path)
            if len(long_ds) > 0:
                loader_L = DataLoader(long_ds, batch_size=1, shuffle=False)
                for img_L, mask_L, c_ids, b_names in tqdm(loader_L, desc=f"  [Long Axis]", leave=False):
                    img_L, c_ids = img_L.to(device), c_ids.to(device)
                    img_L.requires_grad_(True)
                    
                    cam_mask = cam_extractor_L.generate_cam(img_L, center_id=c_ids, is_long=True)
                    
                    raw_img = img_L[0].detach().cpu().numpy().transpose(1, 2, 0)
                    raw_img = np.clip(inv_norm(image=raw_img)['image'] * 255, 0, 255).astype(np.uint8)
                    raw_img_bgr = cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR)

                    overlay = overlay_cam_on_image(raw_img_bgr, cam_mask, colormap=cv2.COLORMAP_JET)

                    save_path = os.path.join(save_dir_L, f"{b_names[0]}_GradCAM.jpg")
                    cv2.imwrite(save_path, overlay)

            short_ds = TestShortDataset(center_name, center_path)
            if len(short_ds) > 0:
                loader_S = DataLoader(short_ds, batch_size=1, shuffle=False)
                for img_S, mask_S, b_names in tqdm(loader_S, desc=f"  [Short Axis]", leave=False):
                    img_S = img_S.to(device)
                    img_S.requires_grad_(True)
                    
                    cam_mask = cam_extractor_S.generate_cam(img_S, is_long=False, target_class=2)
                    
                    raw_img = img_S[0].detach().cpu().numpy().transpose(1, 2, 0)
                    raw_img = np.clip(inv_norm(image=raw_img)['image'] * 255, 0, 255).astype(np.uint8)
                    raw_img_bgr = cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR)

                    overlay = overlay_cam_on_image(raw_img_bgr, cam_mask, colormap=cv2.COLORMAP_JET)
                    
                    save_path = os.path.join(save_dir_S, f"{b_names[0]}_GradCAM.jpg")
                    cv2.imwrite(save_path, overlay)

        cam_extractor_L.remove_hooks()
        cam_extractor_S.remove_hooks()

    print("\nFinish extracting Grad-CAM!")
    print(f"All the figures are saved to {OUTPUT_DIR}.")

if __name__ == "__main__":
    main()