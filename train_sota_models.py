import os
import sys
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SUB_FOLDER = os.path.join(PROJECT_ROOT, "Multicenter_Dual_Refined")
if PROJECT_ROOT not in sys.path: sys.path.append(PROJECT_ROOT)
if SUB_FOLDER not in sys.path: sys.path.append(SUB_FOLDER)

from SOTA_Models import get_sota_model
from Multicenter_Dual_Refined.dataset_multicenter_dual import get_multicenter_dual_loader
from Multicenter_Dual_Refined.train_multicenter_dual import (
    calculate_metrics_binary, calculate_metrics_multiclass,
    DiceLossBinary, DiceLossMultiClass
)

def train_sota_expert_fold(model_name, fold_idx):
    device = torch.device('cuda')
    
    DATA_DIR = os.path.join(PROJECT_ROOT, "Multicenter_Dual_Refined", "Multicenter_Dual_Refined_5Folds", f"Fold_{fold_idx}")
    
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "SOTA_Benchmark", model_name, f"Fold_{fold_idx}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    LOG_FILE = os.path.join(OUTPUT_DIR, "training_log.txt")
    
    print(f"\n[SOTA baseline] {model_name.upper()} | training expert: Fold {fold_idx}/5")
    
    model = get_sota_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    
    train_loader = get_multicenter_dual_loader(DATA_DIR, batch_size=8, split='train', num_workers=0)
    val_loader = get_multicenter_dual_loader(DATA_DIR, batch_size=8, split='val', num_workers=0)
    
    bce_fn = nn.BCEWithLogitsLoss()
    dice_bin_fn = DiceLossBinary()
    ce_S = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 0.4, 0.5]).to(device))
    dice_S = DiceLossMultiClass(num_classes=3)
    
    best_combined_score = 0
    
    for epoch in range(1, 151):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"[{model_name}] F{fold_idx} Ep {epoch}", leave=False)
        
        for img_L, mask_L, center_id, img_S, mask_S, has_short, _ in pbar:
            img_L, mask_L = img_L.to(device), mask_L.unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                out_L = model.forward_long(img_L, center_id)
                loss_L = bce_fn(out_L, mask_L) + dice_bin_fn(out_L, mask_L)
                
                loss_S = torch.tensor(0.0, device=device)
                v_idx = torch.where(has_short)[0]
                if len(v_idx) > 0:
                    out_S = model.forward_short(img_S[v_idx].to(device))
                    loss_S = ce_S(out_S, mask_S[v_idx].to(device)) + dice_S(out_S, mask_S[v_idx].to(device))
                
                loss = 2.0 * loss_L + 1.0 * loss_S
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        model.eval()
        v_dice_L, v_dice_S, cnt_S = 0, 0, 0
        with torch.no_grad():
            for img_L, mask_L, center_id, img_S, mask_S, has_short, _ in val_loader:
                img_L, mask_L = img_L.to(device), mask_L.unsqueeze(1).to(device)
                
                out_L = model.forward_long(img_L, center_id)
                pred_L = (torch.sigmoid(out_L) > 0.5).float()
                v_dice_L += calculate_metrics_binary(pred_L, mask_L) * img_L.size(0)
                
                v_idx = torch.where(has_short)[0]
                if len(v_idx) > 0:
                    out_S = model.forward_short(img_S[v_idx].to(device))
                    pred_S = torch.argmax(out_S, dim=1)
                    v_dice_S += calculate_metrics_multiclass(pred_S, mask_S[v_idx].to(device)) * len(v_idx)
                    cnt_S += len(v_idx)
                    
        avg_L = v_dice_L / len(val_loader.dataset)
        avg_S = v_dice_S / cnt_S if cnt_S > 0 else 0
        combined = (avg_L + avg_S) / 2.0
        
        log_msg = f"Ep {epoch:03d} | Loss: {epoch_loss/len(train_loader):.4f} | Val L: {avg_L:.4f} | Val S: {avg_S:.4f} | Comb: {combined:.4f}"
        
        if combined > best_combined_score or epoch % 10 == 0:
            print(log_msg)
            
        with open(LOG_FILE, "a") as f: f.write(log_msg + "\n")
        
        if combined > best_combined_score:
            best_combined_score = combined
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
            
    print(f"Expert Fold {fold_idx} training finished. The best combined score: {best_combined_score:.4f}")

def main():
    sota_models = ['unet', 'unet++', 'attention_unet', 'nnunet_proxy', 'transunet', 'swinunet']
    
    for m_name in sota_models:
        for fold_idx in range(1, 6):
            train_sota_expert_fold(m_name, fold_idx)

if __name__ == "__main__":
    main()