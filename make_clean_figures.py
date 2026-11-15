"""
make_clean_figures.py — regenerate Figures 4.2 (box), 4.3 (violin), 4.4 (PR scatter)
on the clean patient-level split, in one inference pass. CPU-safe.
Run:  set CUDA_VISIBLE_DEVICES=-1
      python make_clean_figures.py --config config.yaml
"""
import argparse, yaml, numpy as np, torch
import matplotlib.pyplot as plt
from scipy.stats import skew
from dataset import get_dataloaders
from wilcoxon_test_corrected import load_baseline_model, load_dbat_model

MINPIX=10; THR=0.5

@torch.no_grad()
def per_image(model, loader, device):
    """{stem: (iou, precision, recall)} for tumour-present slices."""
    out={}
    for batch in loader:
        if len(batch)==3: imgs,masks,stems=batch
        else: raise RuntimeError("need stems")
        imgs=imgs.to(device)
        pr=(torch.sigmoid(model(imgs))>THR).float().cpu()
        pr=pr.view(pr.size(0),-1)
        lb=(masks.view(masks.size(0),-1)>0.5).float()
        for i in range(pr.size(0)):
            l=lb[i]; 
            if l.sum()<MINPIX: continue
            p=pr[i]
            tp=(p*l).sum().item(); fp=(p*(1-l)).sum().item(); fn=((1-p)*l).sum().item()
            iou=tp/(tp+fp+fn+1e-6); prec=tp/(tp+fp+1e-6); rec=tp/(tp+fn+1e-6)
            out[stems[i]]=(iou,prec,rec)
    return out

def main(a):
    cfg=yaml.safe_load(open(a.config))
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("Device:",dev)
    Ls=get_dataloaders(cfg,model_type="swin",return_stem=True)
    Lu=get_dataloaders(cfg,model_type="unet",return_stem=True)
    D={}
    for k,L in [("unet",Lu),("swin",Ls),("hybrid",Ls)]:
        m=load_baseline_model(cfg,k,dev)
        if m: D[k]=per_image(m,L["test"],dev); del m; torch.cuda.empty_cache()
    for lt in ["combined","bwfd"]:
        m=load_dbat_model(cfg,lt,dev)
        if m: D[f"dbat_{lt}"]=per_image(m,Ls["test"],dev); del m; torch.cuda.empty_cache()

    order=["unet","swin","hybrid","dbat_combined","dbat_bwfd"]
    labels=["U-Net","Swin-Tiny","Hybrid","DBAT+\nBCE+Dice","DBAT+\nBWFD"]
    present=[k for k in order if k in D]
    shared=sorted(set.intersection(*[set(D[k]) for k in present]))
    print(f"n = {len(shared)} shared tumour-present images")
    iou={k:np.array([D[k][s][0] for s in shared]) for k in present}
    prec={k:np.array([D[k][s][1] for s in shared]) for k in present}
    rec={k:np.array([D[k][s][2] for s in shared]) for k in present}
    lab=[labels[order.index(k)] for k in present]
    colors=["#cfe0ef","#cfe0ef","#cfe0ef","#cfe0ef","#2c5f8a"][:len(present)]
    for k in present:
        print(f"  {k:14s} median={np.median(iou[k]):.4f} mean={iou[k].mean():.4f} skew={skew(iou[k]):+.3f}")

    # ---- Fig 4.2 boxplots ----
    fig,ax=plt.subplots(figsize=(9,5.5))
    bp=ax.boxplot([iou[k] for k in present],labels=lab,patch_artist=True,widths=0.6,
        medianprops=dict(color="#b22222",linewidth=2),
        flierprops=dict(marker='o',markersize=3,markerfacecolor='#888',markeredgecolor='none',alpha=0.5))
    for patch,c in zip(bp['boxes'],colors): patch.set_facecolor(c)
    ax.set_ylabel("Per-image IoU (tumour-present)",fontsize=11)
    ax.set_title(f"Per-image IoU distribution by model (n={len(shared)})",fontsize=11.5)
    ax.grid(axis="y",linestyle="--",alpha=0.3)
    plt.tight_layout(); plt.savefig("results/figure_4_2_boxplots.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close()
    print("saved -> results/figure_4_2_boxplots.png")

    # ---- Fig 4.3 violins ----
    fig,ax=plt.subplots(figsize=(9,5.5))
    vp=ax.violinplot([iou[k] for k in present],showmedians=True,widths=0.8)
    for i,b in enumerate(vp['bodies']):
        b.set_facecolor(colors[i]); b.set_edgecolor("#33516b"); b.set_alpha(0.85)
    for part in ['cmedians','cbars','cmins','cmaxes']:
        if part in vp: vp[part].set_edgecolor("#b22222" if part=='cmedians' else "#555")
    ax.set_xticks(np.arange(1,len(present)+1)); ax.set_xticklabels(lab)
    ax.set_ylabel("Per-image IoU (tumour-present)",fontsize=11)
    ax.set_title(f"Per-image IoU density by model (n={len(shared)})",fontsize=11.5)
    ax.grid(axis="y",linestyle="--",alpha=0.3)
    plt.tight_layout(); plt.savefig("results/figure_4_3_violins.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close()
    print("saved -> results/figure_4_3_violins.png")

    # ---- Fig 4.4 PR scatter (per-image, by model, with centroids) ----
    pcolors=["#9e9e9e","#4a90c0","#6ab04c","#e67e22","#b22222"][:len(present)]
    fig,ax=plt.subplots(figsize=(7.5,6.5))
    for k,c,nm in zip(present,pcolors,lab):
        ax.scatter(rec[k],prec[k],s=10,color=c,alpha=0.28,edgecolors='none')
        ax.scatter(rec[k].mean(),prec[k].mean(),s=160,color=c,edgecolors='white',
                   linewidths=1.5,marker='o',zorder=5,label=nm.replace("\n"," "))
    ax.set_xlabel("Recall",fontsize=11); ax.set_ylabel("Precision",fontsize=11)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_title(f"Per-image precision vs recall by model (n={len(shared)}; large markers = means)",fontsize=10.5)
    ax.grid(linestyle="--",alpha=0.3); ax.legend(loc="upper right",fontsize=8,frameon=True)
    plt.tight_layout(); plt.savefig("results/figure_4_4_pr_scatter.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close()
    print("saved -> results/figure_4_4_pr_scatter.png")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args())
