"""
final_stats.py — manuscript Table 3 stats on the clean split.
DBAT+BWFD and DBAT+Combined vs each baseline (Canny, U-Net, Swin, Hybrid):
Z, median paired ΔIoU, 95% bootstrap CI (10,000 resamples), r, Holm p.
Loads Hybrid -> run on CPU.  Run:
    set CUDA_VISIBLE_DEVICES=-1
    python final_stats.py --config config.yaml
"""
import argparse, csv, yaml, numpy as np, torch
from dataset import get_dataloaders
from wilcoxon_test_corrected import (get_per_image_iou_dl, get_classical_iou_dict,
    load_baseline_model, load_dbat_model, paired_wilcoxon, holm_bonferroni)
THR=0.5; MINPIX=10; RNG=np.random.default_rng(42)

def boot_ci(a,b,n=10000):
    shared=sorted(set(a)&set(b)); d=np.array([a[s]-b[s] for s in shared])
    meds=np.array([np.median(RNG.choice(d,size=len(d),replace=True)) for _ in range(n)])
    return float(np.percentile(meds,2.5)), float(np.percentile(meds,97.5))

def main(ar):
    cfg=yaml.safe_load(open(ar.config)); dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("Device:",dev)
    Ls=get_dataloaders(cfg,model_type="swin",return_stem=True); Lu=get_dataloaders(cfg,model_type="unet",return_stem=True)
    iou={}
    iou["canny"]=get_classical_iou_dict(cfg,"canny",THR,MINPIX)
    for k,L in [("unet",Lu),("swin",Ls),("hybrid",Ls)]:
        m=load_baseline_model(cfg,k,dev)
        if m: iou[k]=get_per_image_iou_dl(m,L["test"],dev,THR,MINPIX); del m; torch.cuda.empty_cache()
    for lt in ["combined","bwfd"]:
        m=load_dbat_model(cfg,lt,dev)
        if m: iou[f"dbat_{lt}"]=get_per_image_iou_dl(m,Ls["test"],dev,THR,MINPIX); del m; torch.cuda.empty_cache()

    for proposed,tag in [("dbat_bwfd","DBAT+BWFD"),("dbat_combined","DBAT+BCE+Dice")]:
        comps=[(f"{tag} vs Canny","canny"),(f"{tag} vs U-Net","unet"),
               (f"{tag} vs Swin-Tiny","swin"),(f"{tag} vs Hybrid","hybrid")]
        rows=[]; pv=[]
        for lab,kb in comps:
            r=paired_wilcoxon(iou[proposed],iou[kb]); lo,hi=boot_ci(iou[proposed],iou[kb])
            rows.append((lab,r,lo,hi)); pv.append(r["p"])
        ph,rej=holm_bonferroni(np.array(pv),0.05)
        print(f"\n===== {tag} vs baselines (n paired shown; Holm) =====")
        print(f"{'Comparison':<26}{'Z':>8}{'medDiff':>9}{'95% CI':>18}{'r':>7}{'pHolm':>9}{'sig':>5}")
        out=[]
        for (lab,r,lo,hi),p_h,rj in zip(rows,ph,rej):
            print(f"{lab:<26}{r['z']:>8.2f}{r['median_diff']:>+9.4f}   [{lo:+.4f},{hi:+.4f}]{r['effect_size']:>7.3f}{p_h:>9.4f}{('Yes' if rj else 'No'):>5}")
            out.append(dict(comparison=lab,n=r['n_paired'],Z=round(r['z'],2),median_diff=round(r['median_diff'],4),
                ci_low=round(lo,4),ci_high=round(hi,4),r=round(r['effect_size'],3),p=r['p'],p_holm=float(p_h),
                sig=('Yes' if rj else 'No')))
        with open(f"results/final_stats_{proposed}.csv","w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print("\nSaved -> results/final_stats_dbat_bwfd.csv , results/final_stats_dbat_combined.csv")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args())
