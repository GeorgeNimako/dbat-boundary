"""
ablation_eval.py — clean-split loss ablation on DBAT.
Aggregate metrics use evaluate_dl_model (the SAME batch-averaged MetricTracker
as the main benchmark, so numbers match the main results table).
Per-image paired Wilcoxon (Holm) uses the audited per-image machinery.
DBAT-only -> GPU safe.  Run:
    set WANDB_MODE=disabled
    python ablation_eval.py --config config.yaml
"""
import argparse, csv, yaml, numpy as np, torch
from dataset import get_dataloaders
from evaluate import evaluate_dl_model
from wilcoxon_test_corrected import get_per_image_iou_dl, load_dbat_model, paired_wilcoxon, holm_bonferroni
THR=0.5; MINPIX=10

def main(a):
    cfg=yaml.safe_load(open(a.config))
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("Device:",dev)
    L=get_dataloaders(cfg,model_type="swin")
    Ls=get_dataloaders(cfg,model_type="swin",return_stem=True)
    variants=[("BCE+Dice","combined"),("Focal+Dice","focaldice"),
              ("conn@0.1","focaldice_conn01"),("BWFD (proposed)","bwfd")]
    agg={}; perimg={}
    for name,key in variants:
        m=load_dbat_model(cfg,key,dev)
        if m is None: print(f"[skip] {name}"); continue
        agg[name]=evaluate_dl_model(m, L["test"], dev, cfg)
        perimg[name]=get_per_image_iou_dl(m, Ls["test"], dev, THR, MINPIX)
        del m; torch.cuda.empty_cache()
        print(f"  {name:16s} IoU={agg[name]['iou']:.4f} F1={agg[name]['f1']:.4f} P={agg[name]['precision']:.4f} R={agg[name]['recall']:.4f}")

    print("\n===== ABLATION - aggregate (batch-averaged, matches main table) =====")
    print(f"{'Variant':<18}{'Precision':>10}{'Recall':>9}{'F1':>8}{'IoU':>8}{'Dice':>8}")
    rowsA=[]
    for name,_ in variants:
        if name in agg:
            d=agg[name]; print(f"{name:<18}{d['precision']:>10.4f}{d['recall']:>9.4f}{d['f1']:>8.4f}{d['iou']:>8.4f}{d['dice']:>8.4f}")
            rowsA.append(dict(variant=name,precision=round(d['precision'],4),recall=round(d['recall'],4),
                              f1=round(d['f1'],4),iou=round(d['iou'],4),dice=round(d['dice'],4)))

    comps=[("Focal+Dice vs BCE+Dice","Focal+Dice","BCE+Dice"),
           ("conn@0.1 vs Focal+Dice","conn@0.1","Focal+Dice"),
           ("BWFD vs Focal+Dice","BWFD (proposed)","Focal+Dice"),
           ("BWFD vs BCE+Dice","BWFD (proposed)","BCE+Dice")]
    rows=[]; pvals=[]
    for lab,ka,kb in comps:
        if ka in perimg and kb in perimg:
            r=paired_wilcoxon(perimg[ka],perimg[kb]); rows.append((lab,r)); pvals.append(r["p"])
    ph,rej=holm_bonferroni(np.array(pvals),0.05)
    print("\n===== ABLATION - per-image paired Wilcoxon (Holm) =====")
    print(f"{'Comparison':<26}{'medDiff':>9}{'p':>9}{'pHolm':>9}{'r':>7}{'sig':>5}")
    rowsW=[]
    for (lab,r),p_h,rj in zip(rows,ph,rej):
        print(f"{lab:<26}{r['median_diff']:>+9.4f}{r['p']:>9.4f}{p_h:>9.4f}{r['effect_size']:>7.3f}{('Yes' if rj else 'No'):>5}")
        rowsW.append(dict(comparison=lab,median_diff=round(r['median_diff'],4),p=r['p'],
                          p_holm=float(p_h),effect_size=round(r['effect_size'],3),significant=('Yes' if rj else 'No')))
    with open("results/ablation_clean_agg.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rowsA[0].keys())); w.writeheader(); w.writerows(rowsA)
    with open("results/ablation_clean_wilcoxon.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rowsW[0].keys())); w.writeheader(); w.writerows(rowsW)
    print("\nSaved -> results/ablation_clean_agg.csv , results/ablation_clean_wilcoxon.csv")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args())
