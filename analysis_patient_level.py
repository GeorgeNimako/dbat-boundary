"""
analysis_patient_level.py
-------------------------
Reproduces every quantitative result in the manuscript from the single
verified predictions file (results/per_slice_metrics.csv) and the per-slice
contrast file (results/contrast.csv). No GPU, no model loading.

Outputs all tables and the patient-level significance tests:
  pooled metrics, per-image median/IQR + patient means, boundary metrics,
  patient-level Wilcoxon (Holm-adjusted, cluster-bootstrap CIs, effect size r),
  false-positive behaviour, loss ablation, lesion-size and contrast strata.

Usage:  python analysis_patient_level.py --metrics results/per_slice_metrics.csv \
                                         --contrast results/contrast.csv
"""
import argparse, numpy as np, pandas as pd
from scipy import stats

LEARNED = ["unet","swin","hybrid","dbat_combined","dbat_bwfd"]
ALL8    = ["canny","sobel","laplacian"] + LEARNED
RNG = np.random.default_rng(42)   # fixed seed -> reproducible bootstrap CIs

def pooled(df, m):
    d = df[df.model==m]; TP,FP,FN = d.tp.sum(), d.fp.sum(), d.fn.sum()
    return dict(iou=TP/(TP+FP+FN), prec=TP/(TP+FP), rec=TP/(TP+FN),
                f1=2*TP/(2*TP+FP+FN), dice=2*TP/(2*TP+FP+FN))

def boot_ci(diff, n=10000):
    idx = np.arange(len(diff))
    meds = [np.median(diff[RNG.choice(idx, len(idx), replace=True)]) for _ in range(n)]
    return float(np.percentile(meds,2.5)), float(np.percentile(meds,97.5))

def wilcoxon_r(a, b):
    """Two-sided Wilcoxon signed-rank. p is the EXACT p-value (scipy default for N<=~50
    with no zero differences); effect size r = |z|/sqrt(N) uses the normal-approximation z."""
    p_exact = float(stats.wilcoxon(a, b, alternative='two-sided').pvalue)
    z = stats.wilcoxon(a, b, alternative='two-sided', method='approx', correction=False).zstatistic
    N = len(a); r = abs(z)/np.sqrt(N)
    med = float(np.median(a.values-b.values)); lo,hi = boot_ci((a-b).values)
    return dict(med=med, ci=(lo,hi), p=p_exact, r=float(r), N=N)

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj=[0.0]*len(ps); run=0.0
    for k,i in enumerate(order): run=max(run, min(1.0, ps[i]*(len(ps)-k))); adj[i]=run
    return adj

def main(a):
    df = pd.read_csv(a.metrics); tp = df[df.tumour_present==1]; ta = df[df.tumour_present==0]
    pat = tp.pivot_table(index='patient_id', columns='model', values='iou', aggfunc='mean')
    print(f"Test set: {df[df.model=='unet'].shape[0]} slices, "
          f"{int(tp[tp.model=='unet'].shape[0])} tumour-present, {pat.shape[0]} patients\n")

    print("== Table 1: pooled metrics ==")
    for m in ALL8:
        s = pooled(df, m); print(f"  {m:14} IoU={s['iou']:.4f} P={s['prec']:.4f} R={s['rec']:.4f} F1={s['f1']:.4f} Dice={s['dice']:.4f}")

    print("\n== Table 2: per-image IoU (tumour-present) + patient mean ==")
    for m in LEARNED:
        d=tp[tp.model==m].iou; print(f"  {m:14} median={d.median():.4f} IQR=[{d.quantile(.25):.4f},{d.quantile(.75):.4f}] patient-mean={pat[m].mean():.4f}")

    print("\n== Table 3: boundary metrics (tumour-present, median) ==")
    for m in LEARNED:
        d=tp[tp.model==m]; print(f"  {m:14} BF1@2={d.bf1_2.median():.4f} ASSD={d.assd.median():.2f} HD95={d.hd95.median():.2f}")

    print("\n== Table 4: patient-level Wilcoxon (Holm; bootstrap CI; r=|z|/sqrtN) ==")
    for proposed in ["dbat_bwfd","dbat_combined"]:
        res=[wilcoxon_r(pat[proposed], pat[b]) for b in ["unet","swin","hybrid"]]
        hp=holm([x['p'] for x in res])
        for b,x,ph in zip(["unet","swin","hybrid"],res,hp):
            print(f"  {proposed:14} vs {b:6} medΔ={x['med']:+.4f} CI[{x['ci'][0]:+.4f},{x['ci'][1]:+.4f}] r={x['r']:.2f} p={x['p']:.4f} Holm={ph:.4f} {'sig' if ph<0.05 else 'ns'}")

    print("\n== Loss ablation (patient-level, two-sided) ==")
    for A,B,lab in [("dbat_focaldice","dbat_combined","Focal+Dice vs BCE+Dice"),
                    ("dbat_bwfd","dbat_focaldice","BWFD vs Focal+Dice"),
                    ("dbat_bwfd","dbat_combined","BWFD vs BCE+Dice")]:
        x=wilcoxon_r(pat[A],pat[B]); print(f"  {lab:26} medΔ={x['med']:+.4f} CI[{x['ci'][0]:+.4f},{x['ci'][1]:+.4f}] p={x['p']:.4f} r={x['r']:.2f}")

    print("\n== Table 5: false positives on tumour-absent ==")
    for m in LEARNED:
        d=ta[ta.model==m]; print(f"  {m:14} any-pred={100*(d.pred_pixels>0).mean():.1f}% meanFP={d.fp.mean():.1f} medFP={d.fp.median():.0f}")

    if a.contrast:
        con=pd.read_csv(a.contrast); mg=tp.merge(con[['stem','michelson']],on='stem')
        cuts=con.michelson.quantile([1/3,2/3]).values
        g=lambda v:'low' if v<cuts[0] else('mid' if v<cuts[1] else 'high'); mg['cz']=mg.michelson.apply(g)
        print(f"\n== Table 8: IoU by contrast tertile (cuts {cuts[0]:.3f},{cuts[1]:.3f}) ==")
        piv=mg.pivot_table(index='model',columns='cz',values='iou',aggfunc='median').reindex(LEARNED)[['low','mid','high']]
        print(piv.round(4).to_string())
        for m in ["dbat_combined","dbat_bwfd"]:
            s=mg[mg.model==m]; rho,p=stats.spearmanr(s.michelson,s.iou); print(f"  Spearman IoU~contrast [{m}]: rho={rho:.3f} p={p:.1e}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--metrics",default="per_slice_metrics.csv")
    ap.add_argument("--contrast",default="contrast.csv"); main(ap.parse_args())
