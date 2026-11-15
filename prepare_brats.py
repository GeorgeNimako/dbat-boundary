"""
prepare_brats.py — convert a BraTS (2019/2018) training set into DBAT's format,
FLAIR modality, NON-TCGA cases only, for a same-modality external validation.

Keeps only cases whose folder name marks a non-TCGA institution (default: CBICA),
and EXCLUDES any 'TCIA'/'TCGA' case so there is zero overlap with your training data.
Extracts axial slices containing tumour; whole-tumour mask = (seg > 0).
Reuses this project's preprocessing so output matches training exactly.

Needs: pip install nibabel
Usage:
  python prepare_brats.py --src path/to/MICCAI_BraTS_2019_Data_Training --out data/external_flair
  (then) set CUDA_VISIBLE_DEVICES=-1
         python evaluate_dbat.py --config config_external_flair.yaml --qualitative 0
"""
import argparse, yaml, numpy as np
from pathlib import Path
import nibabel as nib
from preprocessing import resize, normalize, apply_gaussian, generate_edge_map, to_binary_label

def find(case_dir, suffixes):
    for s in suffixes:
        hits=list(case_dir.glob(f"*{s}"))
        if hits: return hits[0]
    return None

def main(a):
    cfg=yaml.safe_load(open(a.config)); size=cfg["dataset"]["image_size"]; pp=cfg["preprocessing"]
    out=Path(a.out); proc=out/"processed"; edge=out/"edge_maps"
    proc.mkdir(parents=True,exist_ok=True); edge.mkdir(parents=True,exist_ok=True)
    keep=a.keep.upper(); excl=[x.strip().upper() for x in a.exclude.split(",") if x.strip()]
    cases=[d for d in Path(a.src).rglob("*") if d.is_dir() and
           (find(d,["_flair.nii.gz","_flair.nii","flair.nii.gz"]) is not None)]
    print(f"found {len(cases)} case folders with FLAIR")
    stems=[]; present=0; used=0; skipped_tcga=0
    for d in cases:
        name=d.name.upper()
        if any(x in name for x in excl): skipped_tcga+=1; continue
        if keep and keep not in name: continue   # keep only this institution (e.g. CBICA)
        fl=find(d,["_flair.nii.gz","_flair.nii","flair.nii.gz"])
        sg=find(d,["_seg.nii.gz","_seg.nii","seg.nii.gz"])
        if fl is None or sg is None: continue
        vol=nib.load(str(fl)).get_fdata().astype(np.float32)
        seg=nib.load(str(sg)).get_fdata()
        used+=1
        Z=vol.shape[2]
        for z in range(Z):
            m=(seg[:,:,z]>0).astype(np.uint8)
            if m.sum()<20: continue             # tumour-present axial slices only
            img=vol[:,:,z]
            img_f=apply_gaussian(normalize(resize(img,size)),kernel=pp["gaussian_kernel"],sigma=pp["gaussian_sigma"])
            lbl=to_binary_label(generate_edge_map(resize((m*255).astype(np.uint8),size)))
            stem=f"brats_{d.name}_z{z:03d}"
            np.save(proc/f"{stem}.npy",img_f.astype(np.float32)); np.save(edge/f"{stem}.npy",lbl)
            stems.append(stem); present+=int(lbl.sum()>=10)
            if a.max_per_case and (z and len([s for s in stems if d.name in s])>=a.max_per_case): break
    for n in ("test.txt","train.txt","val.txt"): (proc/n).write_text("\n".join(stems))
    print(f"excluded TCGA/TCIA cases: {skipped_tcga}")
    print(f"kept institution '{keep}': {used} cases  ->  {len(stems)} tumour slices  (edge>=10px: {present})")
    print(f"saved -> {proc} and {edge}")
    print("run:  set CUDA_VISIBLE_DEVICES=-1 && python evaluate_dbat.py --config config_external_flair.yaml --qualitative 0")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--src",required=True); ap.add_argument("--out",default="data/external_flair")
    ap.add_argument("--config",default="config.yaml")
    ap.add_argument("--keep",default="CBICA",help="keep only case folders containing this (institution); '' = keep all non-excluded")
    ap.add_argument("--exclude",default="TCIA,TCGA",help="comma list of substrings to exclude (overlap safety)")
    ap.add_argument("--max_per_case",type=int,default=0,help="cap slices per case (0 = all)")
    main(ap.parse_args())
