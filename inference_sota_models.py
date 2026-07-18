import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, linregress
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import time

import matplotlib.pyplot as plt
import matplotlib

try:
    from thop import profile
except ImportError:
    print("[Error] No thop library, please run the command on terminal: pip install thop")
    sys.exit(1)

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.weight'] = 'bold'
matplotlib.rcParams['axes.labelweight'] = 'bold'
matplotlib.rcParams['axes.titleweight'] = 'bold'
matplotlib.rcParams['xtick.labelsize'] = 12
matplotlib.rcParams['ytick.labelsize'] = 12
matplotlib.rcParams['mathtext.default'] = 'regular' 

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from SOTA_Models import get_sota_model

def measure_efficiency(model, device, model_name, output_csv):
    class LongWrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x, c): return self.m.forward_long(x, c)
    class ShortWrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return self.m.forward_short(x)
        
    lw = LongWrapper(model).to(device)
    sw = ShortWrapper(model).to(device)
    lw.eval(); sw.eval()
    
    dummy_L = torch.randn(1, 3, 256, 256).to(device)
    dummy_S = torch.randn(1, 3, 256, 256).to(device)
    dummy_c = torch.tensor([0]).to(device)
    
    flops_L, params_L = profile(lw, inputs=(dummy_L, dummy_c), verbose=False)
    flops_S, params_S = profile(sw, inputs=(dummy_S,), verbose=False)
    
    total_params = (params_L + params_S) / 1e6
    total_flops = (flops_L + flops_S) / 1e9
    
    with torch.no_grad():
        for _ in range(20):
            _ = model.forward_long(dummy_L, dummy_c)
            _ = model.forward_short(dummy_S)
        torch.cuda.synchronize()
        start_time = time.time()
        iters = 100
        for _ in range(iters):
            _ = model.forward_long(dummy_L, dummy_c)
            _ = model.forward_short(dummy_S)
        torch.cuda.synchronize()
        end_time = time.time()
        
    avg_time_ms = ((end_time - start_time) / iters) * 1000
    fps = 1000.0 / avg_time_ms if avg_time_ms > 0 else 0
    
    print(f"\n[Efficiency analysis] {model_name} | Parameter: {total_params:.2f} M | FLOP: {total_flops:.2f} GFLOPs | Inference time: {avg_time_ms:.2f} ms/frame | FPS: {fps:.2f}")
    
    df_new = pd.DataFrame([{
        'Model': model_name,
        'Params (M)': round(total_params, 2),
        'FLOPs (G)': round(total_flops, 2),
        'Inference Time (ms)': round(avg_time_ms, 2),
        'FPS': round(fps, 2)
    }])
    
    if os.path.exists(output_csv):
        df_old = pd.read_csv(output_csv)
        df = pd.concat([df_old, df_new], ignore_index=True)
        df = df.drop_duplicates(subset=['Model'], keep='last')
    else:
        df = df_new
    df.to_csv(output_csv, index=False)


def calculate_comprehensive_metrics(pred, gt, eps=1e-7):
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
    
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))
    
    dsc = (2. * tp + eps) / (2. * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    voe = 1.0 - iou
    rvd = (np.sum(pred) - np.sum(gt)) / (np.sum(gt) + eps)
    pa = (tp + tn) / (tp + fp + fn + tn)
    
    if np.sum(pred) > 0 and np.sum(gt) > 0:
        p_uint = pred.astype(np.uint8)
        g_uint = gt.astype(np.uint8)
        
        c_p, _ = cv2.findContours(p_uint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c_g, _ = cv2.findContours(g_uint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if c_p and c_g:
            p_pts = np.vstack(c_p).squeeze(1)
            g_pts = np.vstack(c_g).squeeze(1)
            
            if p_pts.ndim == 1: p_pts = np.expand_dims(p_pts, 0)
            if g_pts.ndim == 1: g_pts = np.expand_dims(g_pts, 0)
            
            d_mat = cdist(p_pts, g_pts, metric='euclidean')
            p_to_g = np.min(d_mat, axis=1)
            g_to_p = np.min(d_mat, axis=0)
            
            hd95 = max(np.percentile(p_to_g, 95), np.percentile(g_to_p, 95))
            assd = (np.sum(p_to_g) + np.sum(g_to_p)) / (len(p_to_g) + len(g_to_p))
        else:
            hd95, assd = 50.0, 50.0 
    else:
        hd95, assd = 50.0, 50.0 
        
    return dsc, iou, hd95, assd, voe, rvd, pa

def apply_bold_ticks(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontweight('bold')

def plot_academic_correlation(gt_area, pred_area, output_dir, prefix="Global", axis_name="Long_Axis"):
    plt.figure(figsize=(7, 6))
    plt.scatter(gt_area, pred_area, color='#3498db', alpha=0.7, edgecolors='black', s=50)
    slope, intercept, r_value, p_value, std_err = linregress(gt_area, pred_area)
    x_range = np.linspace(min(gt_area)*0.9, max(gt_area)*1.1, 100)
    plt.plot(x_range, intercept + slope * x_range, 'r-', linewidth=2.5, label=f'Fit: y = {slope:.2f}x + {intercept:.2f}')
    max_val = max(np.max(gt_area), np.max(pred_area)) * 1.1
    plt.plot([0, max_val], [0, max_val], 'k--', linewidth=2, label='Ideal (y=x)')
    plt.title(f'{prefix} Correlation Analysis ({axis_name.replace("_", " ")})', fontsize=16, fontweight='bold')
    plt.xlabel('Ground Truth Area (pixels)', fontsize=14, fontweight='bold')
    plt.ylabel('Predicted Area (pixels)', fontsize=14, fontweight='bold')
    plt.text(0.05, 0.85, f"Pearson R: {r_value:.4f}\np-value: {p_value:.2e}", 
             transform=plt.gca().transAxes, fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.9, edgecolor='black'))
    plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12}, loc='lower right')
    apply_bold_ticks(plt.gca())
    plt.tight_layout()
    base_path = os.path.join(output_dir, f'{prefix}_{axis_name}_Correlation_Scatter')
    plt.savefig(f'{base_path}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{base_path}.pdf', dpi=300, bbox_inches='tight', format='pdf')
    plt.close()

def plot_academic_bland_altman(gt_area, pred_area, output_dir, prefix="Global", axis_name="Long_Axis"):
    plt.figure(figsize=(7, 6))
    mean_area = (gt_area + pred_area) / 2.0
    diff_area = pred_area - gt_area
    md = np.mean(diff_area)
    sd = np.std(diff_area, axis=0)
    plt.scatter(mean_area, diff_area, color='#2ecc71', alpha=0.7, edgecolors='black', s=50)
    plt.axhline(md, color='red', linestyle='-', linewidth=2.5, label=f'Mean Diff: {md:.2f}')
    plt.axhline(md + 1.96*sd, color='blue', linestyle='--', linewidth=2, label=f'+1.96 SD: {md + 1.96*sd:.2f}')
    plt.axhline(md - 1.96*sd, color='blue', linestyle='--', linewidth=2, label=f'-1.96 SD: {md - 1.96*sd:.2f}')
    plt.title(f'{prefix} Bland-Altman Plot ({axis_name.replace("_", " ")})', fontsize=16, fontweight='bold')
    plt.xlabel('Average Area (pixels)', fontsize=14, fontweight='bold')
    plt.ylabel('Difference (Pred - GT)', fontsize=14, fontweight='bold')
    plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12}, loc='best')
    apply_bold_ticks(plt.gca())
    plt.tight_layout()
    base_path = os.path.join(output_dir, f'{prefix}_{axis_name}_Bland_Altman')
    plt.savefig(f'{base_path}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{base_path}.pdf', dpi=300, bbox_inches='tight', format='pdf')
    plt.close()


class TestLongDataset(Dataset):
    def __init__(self, center_name, center_path):
        self.center_map = {'Center_A': 0, 'Center_B': 1, 'Center_C': 2}
        self.center_id = self.center_map.get(center_name, -1)
        
        self.img_dir = os.path.join(center_path, 'test', 'long_original')
        self.mask_dir = os.path.join(center_path, 'test', 'long_mask')
        self.transform = A.Compose([A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()])
        
        if os.path.exists(self.img_dir):
            self.filenames = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        else:
            self.filenames = []

    def __len__(self): return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        base_name = os.path.splitext(filename)[0]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, filename)), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(os.path.join(self.mask_dir, f"{base_name}.png"), cv2.IMREAD_GRAYSCALE) > 128).astype(np.float32)
        aug = self.transform(image=img, mask=mask)
        return aug['image'], aug['mask'].float(), self.center_id, base_name


class TestShortDataset(Dataset):
    def __init__(self, center_name, center_path):
        self.img_dir = os.path.join(center_path, 'test', 'short_original')
        self.mask_dir = os.path.join(center_path, 'test', 'short_mask')
        self.transform = A.Compose([A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()])
        
        if os.path.exists(self.img_dir):
            self.filenames = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        else:
            self.filenames = []

    def __len__(self): return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        base_name = os.path.splitext(filename)[0]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, filename)), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(os.path.join(self.mask_dir, f"{base_name}.png"), cv2.IMREAD_GRAYSCALE)
        mask = np.zeros_like(raw, dtype=np.uint8)
        mask[(raw > 100) & (raw <= 150)] = 1
        mask[raw > 200] = 2
        aug = self.transform(image=img, mask=mask)
        return aug['image'], aug['mask'].long(), base_name

def post_process_binary(pred_tensor, min_area=200):
    B, C, H, W = pred_tensor.shape
    filtered = torch.zeros_like(pred_tensor)
    for b in range(B):
        p_img = (pred_tensor[b, 0].cpu().numpy() > 0.5).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(p_img, connectivity=8)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                filtered[b, 0][torch.from_numpy(labels == i)] = 1.0
    return filtered.to(pred_tensor.device)

def post_process_multiclass(pred_mask, min_area=80):
    B, H, W = pred_mask.shape
    filtered = pred_mask.clone()
    for b in range(B):
        for cls in [1, 2]:
            cls_img = (pred_mask[b].cpu().numpy() == cls).astype(np.uint8)
            num, labels, stats, _ = cv2.connectedComponentsWithStats(cls_img, connectivity=8)
            for i in range(1, num):
                if stats[i, cv2.CC_STAT_AREA] < min_area:
                    filtered[b][torch.from_numpy(labels == i)] = 0
    return filtered

def ensemble_predict_long(models, img_L, center_id):
    prob_L = torch.zeros((img_L.shape[0], 1, img_L.shape[2], img_L.shape[3]), device=img_L.device)
    for m in models:
        out1 = m.forward_long(img_L, center_id)
        out2 = m.forward_long(torch.flip(img_L, [3]), center_id)
        out1 = out1[0] if isinstance(out1, tuple) else out1
        out2 = out2[0] if isinstance(out2, tuple) else out2
        
        prob_L += (torch.sigmoid(out1) + torch.flip(torch.sigmoid(out2), [3])) / 2.0
    return prob_L / len(models)

def ensemble_predict_short(models, img_S):
    prob_S = torch.zeros((img_S.shape[0], 3, img_S.shape[2], img_S.shape[3]), device=img_S.device)
    for m in models:
        out_s = m.forward_short(img_S)
        prob_S += F.softmax(out_s, dim=1)
    pred_S = torch.argmax(prob_S / len(models), dim=1)
    return pred_S

def evaluate_sota_model(model_name):
    device = torch.device('cuda')
    BASE_DIR = os.path.join(PROJECT_ROOT, "Multicenter_Dual_Refined", "Cleaned_MultiCenter_Data_Refined")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "SOTA_Benchmark", model_name, "Inference_Results_Fold1")
    VIS_DIR = os.path.join(OUTPUT_DIR, "Visualizations")
    PLOT_DIR = os.path.join(OUTPUT_DIR, "Clinical_Analysis_Plots")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    models = []
    for f in range(1, 6): 
        pth = os.path.join(PROJECT_ROOT, "SOTA_Benchmark", model_name, f"Fold_{f}", "best_model.pth")
        if os.path.exists(pth):
            m = get_sota_model(model_name).to(device)
            m.load_state_dict(torch.load(pth, map_location=device))
            m.eval()
            models.append(m)
            
    if not models:
        print(f"[Warning] not found the weights for {model_name}, skip the inference.")
        return

    eff_csv_path = os.path.join(PROJECT_ROOT, "SOTA_Benchmark", "Computational_Efficiency_Report.csv")
    measure_efficiency(models[0], device, model_name.upper(), eff_csv_path)

    centers = ['Center_A', 'Center_B', 'Center_C', 'Center_D']
    all_summary_results = []
    
    global_gt_areas_L = []
    global_pred_areas_L = []
    global_gt_areas_S = []
    global_pred_areas_S = []
    
    print(f"\n[SOTA inference] Model: {model_name.upper()} | Expert number: {len(models)}")

    for center_name in centers:
        center_path = os.path.join(BASE_DIR, center_name)
        if not os.path.exists(os.path.join(center_path, 'test')): continue
            
        print(f"Evaluating the dataset in {center_name}")
        site_vis_dir = os.path.join(VIS_DIR, center_name)
        os.makedirs(site_vis_dir, exist_ok=True)
        
        site_metrics_list = []
        
        long_ds = TestLongDataset(center_name, center_path)
        if len(long_ds) > 0:
            loader_L = DataLoader(long_ds, batch_size=1, shuffle=False)
            with torch.no_grad():
                for img_L, mask_L, c_ids, b_names in tqdm(loader_L, desc=f"  [Long Axis]", leave=False):
                    img_L, mask_L, c_ids = img_L.to(device), mask_L.to(device), c_ids.to(device)
                    
                    prob_L = ensemble_predict_long(models, img_L, c_ids)
                    pred_L = post_process_binary(prob_L, min_area=200)
                    
                    pred_L_np = pred_L[0, 0].cpu().numpy()
                    gt_L_np = mask_L[0].cpu().numpy()
                    
                    pred_area_L = np.sum(pred_L_np)
                    gt_area_L = np.sum(gt_L_np)
                    global_pred_areas_L.append(pred_area_L)
                    global_gt_areas_L.append(gt_area_L)
                    
                    dsc, iou, hd95, assd, voe, rvd, pa = calculate_comprehensive_metrics(pred_L_np, gt_L_np)
                    site_metrics_list.append({
                        'ID': b_names[0], 'View': 'Long', 'DSC': dsc, 'IoU': iou, 
                        'HD95': hd95, 'ASSD': assd, 'VOE': voe, 'RVD': rvd, 'PA': pa
                    })
                    
                    raw_img_path = os.path.join(center_path, 'test', 'long_original', f"{b_names[0]}.jpg")
                    img_vis_L = cv2.imread(raw_img_path)
                    if img_vis_L is not None:
                        c_gt, _ = cv2.findContours(gt_L_np.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        c_p, _ = cv2.findContours(pred_L_np.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(img_vis_L, c_gt, -1, (0,0,255), 2)
                        cv2.drawContours(img_vis_L, c_p, -1, (0,255,0), 2)
                        cv2.imwrite(os.path.join(site_vis_dir, f"{b_names[0]}_long.jpg"), img_vis_L)
                        
        short_ds = TestShortDataset(center_name, center_path)
        if len(short_ds) > 0:
            loader_S = DataLoader(short_ds, batch_size=1, shuffle=False)
            with torch.no_grad():
                for img_S, mask_S, b_names in tqdm(loader_S, desc=f"  [Short Axis]", leave=False):
                    img_S, mask_S = img_S.to(device), mask_S.to(device)
                    
                    pred_S = ensemble_predict_short(models, img_S)
                    pred_S = post_process_multiclass(pred_S, min_area=80)
                    
                    pred_S_np = pred_S[0].cpu().numpy()
                    gt_S_np = mask_S[0].cpu().numpy()
                    
                    pred_area_S = np.sum(pred_S_np > 0)
                    gt_area_S = np.sum(gt_S_np > 0)
                    global_pred_areas_S.append(pred_area_S)
                    global_gt_areas_S.append(gt_area_S)
                    
                    dsc, iou, hd95, assd, voe, rvd, pa = calculate_comprehensive_metrics((pred_S_np > 0).astype(np.uint8), (gt_S_np > 0).astype(np.uint8))
                    site_metrics_list.append({
                        'ID': b_names[0], 'View': 'Short', 'DSC': dsc, 'IoU': iou, 
                        'HD95': hd95, 'ASSD': assd, 'VOE': voe, 'RVD': rvd, 'PA': pa
                    })

                    raw_img_S_path = os.path.join(center_path, 'test', 'short_original', f"{b_names[0]}.jpg")
                    img_vis_S = cv2.imread(raw_img_S_path)
                    if img_vis_S is not None:
                        c_gt_outer, _ = cv2.findContours((gt_S_np == 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        c_p_outer, _ = cv2.findContours((pred_S_np == 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(img_vis_S, c_gt_outer, -1, (0,0,255), 2) # red
                        cv2.drawContours(img_vis_S, c_p_outer, -1, (0,255,0), 2) # green
                        
                        c_gt_inner, _ = cv2.findContours((gt_S_np == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        c_p_inner, _ = cv2.findContours((pred_S_np == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(img_vis_S, c_gt_inner, -1, (0,255,255), 2) # cyan
                        cv2.drawContours(img_vis_S, c_p_inner, -1, (255,255,0), 2) # yellow
                        
                        cv2.imwrite(os.path.join(site_vis_dir, f"{b_names[0]}_short.jpg"), img_vis_S)

        if len(site_metrics_list) > 0:
            site_df = pd.DataFrame(site_metrics_list)
            site_df.to_csv(os.path.join(OUTPUT_DIR, f"{center_name}_metrics_detail.csv"), index=False)
            
            site_avg = site_df.mean(numeric_only=True).to_dict()
            site_avg['Center'] = center_name
            all_summary_results.append(site_avg)
            print(f"Avg DSC: {site_avg.get('DSC', 0):.4f} | ASSD: {site_avg.get('ASSD', 0):.4f} | HD95: {site_avg.get('HD95', 0):.4f}")


    if len(all_summary_results) > 0:
        final_df = pd.DataFrame(all_summary_results)
        final_report_path = os.path.join(OUTPUT_DIR, "final_ensemble_report.csv")
        final_df.to_csv(final_report_path, index=False)
        print(f"Finish {model_name.upper()} inference! Results are save to {OUTPUT_DIR}\n")
        
        print(f"Generating the analysis charts for {model_name.upper()}")
        
        if len(global_gt_areas_L) > 5:
            plot_academic_correlation(np.array(global_gt_areas_L), np.array(global_pred_areas_L), PLOT_DIR, prefix="Global", axis_name="Long_Axis")
            plot_academic_bland_altman(np.array(global_gt_areas_L), np.array(global_pred_areas_L), PLOT_DIR, prefix="Global", axis_name="Long_Axis")
            
        if len(global_gt_areas_S) > 5:
            plot_academic_correlation(np.array(global_gt_areas_S), np.array(global_pred_areas_S), PLOT_DIR, prefix="Global", axis_name="Short_Axis")
            plot_academic_bland_altman(np.array(global_gt_areas_S), np.array(global_pred_areas_S), PLOT_DIR, prefix="Global", axis_name="Short_Axis")
            
        print(f"Analysis charts are saved to {PLOT_DIR}\n")

if __name__ == "__main__":
    sota_models_to_evaluate = ['unet', 'unet++', 'attention_unet', 'nnunet_proxy', 'transunet', 'swinunet']
    for m_name in sota_models_to_evaluate:
        evaluate_sota_model(m_name)