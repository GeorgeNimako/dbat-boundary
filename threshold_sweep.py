"""
threshold_sweep.py — honest IoU improvement via decision-threshold tuning.
Tune each model's threshold on VALIDATION (by micro-IoU), report on TEST.
Same procedure for every model. No retraining. Patient-level split unchanged.

Run (CPU, so Hybrid doesn't crash):
    set CUDA_VISIBLE_DEVICES=-1
    python threshold_sweep.py --config config.yaml
"""
import argparse, csv, yaml
from pathlib import Path
import numpy as np, torch
from dataset import get_dataloaders

GRID = np.round(np.arange(0.05, 0.96, 0.025), 4)   # 0.05 .. 0.95 step .025
MIN_PIX = 10

def load_baseline(cfg, key, device):
    from models import build_model
    ck = Path(cfg["paths"]["checkpoints"]) / f"{key}_best.pt"
    if not ck.exists(): print(f"  [skip] {key}"); return None
    m = build_model(cfg, key).to(device)
    m.load_state_dict(torch.load(ck, map_location=device)["model_state"]); m.eval(); return m

def load_dbat(cfg, loss, device):
    from dbat import build_dbat
    ck = Path(cfg["paths"]["checkpoints"]) / f"dbat_{loss}_best.pt"
    if not ck.exists(): print(f"  [skip] dbat_{loss}"); return None
    m = build_dbat(cfg).to(device)
    m.load_state_dict(torch.load(ck, map_location=device)["model_state"]); m.eval(); return m

@torch.no_grad()
def sweep_split(model, loader, device):
    """Return (tp,fp,fn) arrays over GRID for micro-IoU, plus per-image IoU@thr dict-of-lists."""
    g = len(GRID)
    TP = np.zeros(g); FP = np.zeros(g); FN = np.zeros(g)
    per_img = {t: [] for t in range(g)}   # idx -> list of per-image IoU (tumour-present)
    thr = torch.tensor(GRID, dtype=torch.float32, device=device).view(-1,1)
    for batch in loader:
        images, masks = batch[0].to(device), batch[1]
        probs = torch.sigmoid(model(images)).cpu()     # (B,1,H,W) or (B,H,W)
        probs = probs.view(probs.size(0), -1)          # (B, P)
        labs  = (masks.view(masks.size(0), -1) > 0.5).float()  # (B,P)
        for i in range(probs.size(0)):
            p = probs[i]; l = labs[i]
            lsum = l.sum().item()
            preds = (p.unsqueeze(0) > thr.cpu()).float()        # (g,P)
            tp = (preds * l).sum(1).numpy()
            fp = (preds * (1-l)).sum(1).numpy()
            fn = ((1-preds) * l).sum(1).numpy()
            TP += tp; FP += fp; FN += fn
            if lsum >= MIN_PIX:
                iou_i = tp / (tp + fp + fn + 1e-6)
                for k in range(g): per_img[k].append(iou_i[k])
    micro = TP / (TP + FP + FN + 1e-6)
    return micro, per_img

def main(a):
    cfg = yaml.safe_load(open(a.config))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    L_unet = get_dataloaders(cfg, model_type="unet", return_stem=False)
    L_swin = get_dataloaders(cfg, model_type="swin", return_stem=False)

    models = [("U-Net","unet","base","unet"),("Swin-Tiny","swin","base","swin"),
              ("Hybrid","hybrid","base","swin"),
              ("DBAT+Combined","combined","dbat","swin"),("DBAT+BWFD","bwfd","dbat","swin")]
    rows=[]
    for name, key, kind, ltype in models:
        print(f"\n== {name} ==")
        m = load_dbat(cfg, key, dev) if kind=="dbat" else load_baseline(cfg, key, dev)
        if m is None: continue
        L = L_unet if ltype=="unet" else L_swin
        vmicro,_ = sweep_split(m, L["val"], dev)
        best = int(np.argmax(vmicro)); best_t = float(GRID[best])
        tmicro, tper = sweep_split(m, L["test"], dev)
        # index of 0.5 in grid
        i05 = int(np.argmin(np.abs(GRID-0.5)))
        test_iou_05  = float(tmicro[i05])
        test_iou_bt  = float(tmicro[best])
        med_05 = float(np.median(tper[i05])) if tper[i05] else 0.0
        med_bt = float(np.median(tper[best])) if tper[best] else 0.0
        print(f"  best val thr = {best_t:.3f}")
        print(f"  TEST micro-IoU @0.5 = {test_iou_05:.4f}  ->  @{best_t:.3f} = {test_iou_bt:.4f}  (Δ {test_iou_bt-test_iou_05:+.4f})")
        print(f"  TEST per-image median IoU @0.5 = {med_05:.4f} -> @{best_t:.3f} = {med_bt:.4f}")
        rows.append(dict(model=name, best_thr=round(best_t,3),
                         test_microIoU_0p5=round(test_iou_05,4), test_microIoU_tuned=round(test_iou_bt,4),
                         micro_delta=round(test_iou_bt-test_iou_05,4),
                         test_medIoU_0p5=round(med_05,4), test_medIoU_tuned=round(med_bt,4)))
        del m; torch.cuda.empty_cache()

    out = Path(cfg["paths"]["results"]) / "threshold_sweep.csv"
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\n================ SUMMARY (TEST) ================")
    print(f"{'Model':<16}{'thr':>7}{'micro@0.5':>11}{'micro@tuned':>13}{'Δ':>9}{'med@tuned':>11}")
    for r in rows:
        print(f"{r['model']:<16}{r['best_thr']:>7.3f}{r['test_microIoU_0p5']:>11.4f}"
              f"{r['test_microIoU_tuned']:>13.4f}{r['micro_delta']:>+9.4f}{r['test_medIoU_tuned']:>11.4f}")
    print(f"\nSaved -> {out}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args())
