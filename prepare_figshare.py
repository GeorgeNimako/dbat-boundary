"""
prepare_figshare.py — convert the Figshare brain-tumour dataset (Cheng et al.)
into DBAT's preprocessed format, GLIOMA cases only, for external validation.
Reuses this project's own preprocessing functions so the output matches exactly.

Steps for you:
  1. Download the 4 zips from figshare article 1512427 and extract all .mat
     files into one folder, e.g.  data/figshare_raw/
  2. python prepare_figshare.py --src data/figshare_raw --out data/external
  3. (eval) set CUDA_VISIBLE_DEVICES=-1
           python evaluate_dbat.py --config config_external.yaml --qualitative 0
"""
import argparse, yaml, numpy as np, cv2
from pathlib import Path
from preprocessing import resize, normalize, apply_gaussian, generate_edge_map, to_binary_label

def load_mat(fp):
    """Return (image float32 2D, mask uint8 0/255 2D, label int). Handles v7 and v7.3."""
    try:
        from scipy.io import loadmat
        c = loadmat(str(fp), squeeze_me=True, struct_as_record=False)["cjdata"]
        img = np.asarray(c.image, dtype=np.float32)
        msk = np.asarray(c.tumorMask)
        lab = int(np.asarray(c.label).item())
    except Exception:
        import h5py
        with h5py.File(str(fp), "r") as f:
            g = f["cjdata"]
            img = np.asarray(g["image"]).astype(np.float32).T
            msk = np.asarray(g["tumorMask"]).T
            lab = int(np.asarray(g["label"]).ravel()[0])
    msk = np.where(msk > 0, 255, 0).astype(np.uint8)
    return img, msk, lab

def main(a):
    cfg = yaml.safe_load(open(a.config))
    size = cfg["dataset"]["image_size"]; pp = cfg["preprocessing"]
    out = Path(a.out); proc = out/"processed"; edge = out/"edge_maps"
    proc.mkdir(parents=True, exist_ok=True); edge.mkdir(parents=True, exist_ok=True)
    mats = sorted(Path(a.src).rglob("*.mat"))
    print(f"found {len(mats)} .mat files")
    stems=[]; present=0; by_lab={1:0,2:0,3:0}
    for fp in mats:
        try: img,msk,lab = load_mat(fp)
        except Exception as e: print("  skip",fp.name,repr(e)); continue
        by_lab[lab]=by_lab.get(lab,0)+1
        if lab != 2:   # 1=meningioma, 2=glioma, 3=pituitary
            continue
        img_f = apply_gaussian(normalize(resize(img.astype(np.float32), size)),
                               kernel=pp["gaussian_kernel"], sigma=pp["gaussian_sigma"])
        lbl   = to_binary_label(generate_edge_map(resize(msk, size)))
        stem  = f"figshare_{fp.stem}"
        np.save(proc/f"{stem}.npy", img_f.astype(np.float32))
        np.save(edge/f"{stem}.npy", lbl)
        stems.append(stem); present += int(lbl.sum() >= 10)
    for name in ("test.txt","train.txt","val.txt"):
        (proc/name).write_text("\n".join(stems))
    print(f"label counts (all): {by_lab}")
    print(f"glioma cases written: {len(stems)}   tumour-present (>=10 edge px): {present}")
    print(f"saved -> {proc}  and  {edge}")
    print("now run:  set CUDA_VISIBLE_DEVICES=-1 && python evaluate_dbat.py --config config_external.yaml --qualitative 0")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--src",required=True)
    ap.add_argument("--out",default="data/external"); ap.add_argument("--config",default="config.yaml")
    main(ap.parse_args())
