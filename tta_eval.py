"""
tta_eval.py — test-time augmentation (flip TTA), honest, uniform across models.
Averages sigmoid probs over {identity, hflip, vflip, hflip+vflip}, un-flipping
each prediction before averaging. Scores at threshold 0.5 on the TEST set.
Reports per-image median IoU (tumour-present, matches the audited metric) and
micro-IoU, with vs without TTA.

Run (CPU, so Hybrid doesn't crash):
    set CUDA_VISIBLE_DEVICES=-1
    python tta_eval.py --config config.yaml
"""
import argparse, csv, yaml
from pathlib import Path
import numpy as np, torch
from dataset import get_dataloaders

MIN_PIX = 10
THR = 0.5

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

def flips():
    # (forward_fn, inverse_fn) on a (B,1,H,W) or (B,C,H,W) tensor; W=dim -1, H=dim -2
    return [
        (lambda x: x,                         lambda x: x),
        (lambda x: torch.flip(x, [-1]),       lambda x: torch.flip(x, [-1])),
        (lambda x: torch.flip(x, [-2]),       lambda x: torch.flip(x, [-2])),
        (lambda x: torch.flip(x, [-1,-2]),    lambda x: torch.flip(x, [-1,-2])),
    ]

@torch.no_grad()
def eval_model(model, loader, device, use_tta):
    views = flips() if use_tta else [(lambda x:x, lambda x:x)]
    per_img, TP, FP, FN = [], 0.0, 0.0, 0.0
    for batch in loader:
        images, masks = batch[0].to(device), batch[1]
        prob = None
        for fwd, inv in views:
            logits = model(fwd(images))
            p = torch.sigmoid(logits)
            p = inv(p)
            prob = p if prob is None else prob + p
        prob = (prob / len(views)).cpu()
        prob = prob.view(prob.size(0), -1)
        labs = (masks.view(masks.size(0), -1) > 0.5).float()
        pred = (prob > THR).float()
        tp = (pred*labs).sum(1).numpy(); fp=(pred*(1-labs)).sum(1).numpy(); fn=((1-pred)*labs).sum(1).numpy()
        TP += tp.sum(); FP += fp.sum(); FN += fn.sum()
        lsum = labs.sum(1).numpy()
        for i in range(len(lsum)):
            if lsum[i] >= MIN_PIX:
                per_img.append(tp[i]/(tp[i]+fp[i]+fn[i]+1e-6))
    micro = TP/(TP+FP+FN+1e-6)
    return float(np.median(per_img)), float(micro)

def main(a):
    cfg = yaml.safe_load(open(a.config))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("Device:", dev)
    L_unet = get_dataloaders(cfg, model_type="unet", return_stem=False)
    L_swin = get_dataloaders(cfg, model_type="swin", return_stem=False)
    models = [("U-Net","unet","base","unet"),("Swin-Tiny","swin","base","swin"),
              ("Hybrid","hybrid","base","swin"),
              ("DBAT+Combined","combined","dbat","swin"),("DBAT+BWFD","bwfd","dbat","swin")]
    rows=[]
    for name,key,kind,ltype in models:
        print(f"\n== {name} ==")
        m = load_dbat(cfg,key,dev) if kind=="dbat" else load_baseline(cfg,key,dev)
        if m is None: continue
        L = L_unet if ltype=="unet" else L_swin
        med0, mic0 = eval_model(m, L["test"], dev, use_tta=False)
        medT, micT = eval_model(m, L["test"], dev, use_tta=True)
        print(f"  median IoU  no-TTA={med0:.4f}  TTA={medT:.4f}  (Δ {medT-med0:+.4f})")
        print(f"  micro  IoU  no-TTA={mic0:.4f}  TTA={micT:.4f}  (Δ {micT-mic0:+.4f})")
        rows.append(dict(model=name, med_noTTA=round(med0,4), med_TTA=round(medT,4),
                         med_delta=round(medT-med0,4), micro_noTTA=round(mic0,4),
                         micro_TTA=round(micT,4), micro_delta=round(micT-mic0,4)))
        del m; torch.cuda.empty_cache()
    out = Path(cfg["paths"]["results"]) / "tta_eval.csv"
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\n============ SUMMARY (TEST, thr=0.5) ============")
    print(f"{'Model':<16}{'med noTTA':>11}{'med TTA':>10}{'Δmed':>9}{'micro TTA':>11}")
    for r in rows:
        print(f"{r['model']:<16}{r['med_noTTA']:>11.4f}{r['med_TTA']:>10.4f}{r['med_delta']:>+9.4f}{r['micro_TTA']:>11.4f}")
    print(f"\nSaved -> {out}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args())
