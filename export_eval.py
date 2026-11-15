"""
export_eval.py  —  SINGLE verified results export (run once on the GPU machine).
--------------------------------------------------------------------------------
Regenerates per-slice predictions for every model on the patient-level test set
and writes ONE results file that all downstream analysis reads. No training.

Outputs (in results/):
  per_slice_metrics.csv   one row per (model, slice): tp/fp/fn, 5 metrics,
                          boundary-F1@2px, ASSD, HD95, lesion area, patient id
  predictions.npz         bit-packed binary predictions for every model
                          (regenerates any figure without re-running inference)
  export_manifest.json    threshold, counts, env, per-model device used

Usage (in the mri-edge conda env, project root):
  python export_eval.py --config config.yaml
"""
import os, json, argparse, time
import numpy as np
import cv2
import torch
from pathlib import Path

from dataset      import MRIEdgeDataset, get_val_transforms, load_stems
from torch.utils.data import DataLoader
from evaluate     import load_model_from_checkpoint
from evaluate_dbat import load_dbat_checkpoint

TOL = 2  # boundary-F1 tolerance in pixels

# model key -> (builder, three_channel)
def model_specs():
    return [
        ("unet",                  lambda cfg,d: load_model_from_checkpoint(cfg,"unet",d),              False),
        ("swin",                  lambda cfg,d: load_model_from_checkpoint(cfg,"swin",d),              True),
        ("hybrid",                lambda cfg,d: load_model_from_checkpoint(cfg,"hybrid",d),            True),
        ("dbat_combined",         lambda cfg,d: load_dbat_checkpoint(cfg,"combined",d),                True),
        ("dbat_bwfd",             lambda cfg,d: load_dbat_checkpoint(cfg,"bwfd",d),                    True),
        ("dbat_focaldice",        lambda cfg,d: load_dbat_checkpoint(cfg,"focaldice",d),               True),
        ("dbat_focaldice_conn01", lambda cfg,d: load_dbat_checkpoint(cfg,"focaldice_conn01",d),        True),
    ]

def patient_of(stem):            # TCGA_CS_6186_20000601_1 -> TCGA_CS_6186_20000601
    return "_".join(stem.split("_")[:-1])

def lesion_area(cfg, stem):
    pat = patient_of(stem)
    mp = Path(cfg["paths"]["raw_data"]) / pat / f"{stem}_mask.tif"
    if not mp.exists(): return -1
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if m is None: return -1
    sz = cfg["dataset"]["image_size"]
    m = cv2.resize(m, (sz, sz), interpolation=cv2.INTER_NEAREST)
    return int((m > 127).sum())

def boundary_scores(pred, gt, tol=TOL):
    """pred,gt: uint8 {0,1} HxW. Returns bprec,brec,bf1,assd,hd95."""
    ps, gs = int(pred.sum()), int(gt.sum())
    if ps == 0 and gs == 0:
        return 1.0, 1.0, 1.0, 0.0, 0.0
    if ps == 0 or gs == 0:
        return 0.0, 0.0, 0.0, float("nan"), float("nan")
    dt_gt   = cv2.distanceTransform((1 - gt).astype(np.uint8),   cv2.DIST_L2, 3)
    dt_pred = cv2.distanceTransform((1 - pred).astype(np.uint8), cv2.DIST_L2, 3)
    d_p2g = dt_gt[pred > 0]      # pred pixel -> nearest gt
    d_g2p = dt_pred[gt > 0]      # gt pixel   -> nearest pred
    bprec = float((d_p2g <= tol).mean())
    brec  = float((d_g2p <= tol).mean())
    bf1   = 0.0 if (bprec + brec) == 0 else 2 * bprec * brec / (bprec + brec)
    assd  = float((d_p2g.mean() + d_g2p.mean()) / 2)
    hd95  = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
    return bprec, brec, bf1, assd, hd95

@torch.no_grad()
def run_model(key, builder, three_ch, cfg, stems, main_dev):
    # hybrid attention is known to crash on some GPUs -> default CPU; others try GPU then fall back
    dev = torch.device("cpu") if key == "hybrid" else main_dev
    try:
        model = builder(cfg, dev)
    except RuntimeError as e:
        print(f"  [{key}] GPU load failed ({e}); using CPU"); dev = torch.device("cpu"); model = builder(cfg, dev)
    tf = get_val_transforms(cfg)
    ds = MRIEdgeDataset(stems, cfg["paths"]["processed_data"], cfg["paths"]["edge_maps"],
                        transform=tf, three_channel=three_ch, return_stem=True)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    thr = cfg["evaluation"]["threshold"]
    rows, preds = [], np.zeros((len(stems), cfg["dataset"]["image_size"], cfg["dataset"]["image_size"]), np.uint8)
    t0 = time.time()
    for i, (img, lbl, stem) in enumerate(dl):
        stem = stem[0]
        try:
            logits = model(img.to(dev))
        except RuntimeError as e:
            print(f"  [{key}] inference moved to CPU ({str(e)[:60]})"); dev = torch.device("cpu"); model = model.to(dev); logits = model(img.to(dev))
        pred = (torch.sigmoid(logits) > thr).float().squeeze().cpu().numpy().astype(np.uint8)
        gt   = (lbl.squeeze().numpy() > 0.5).astype(np.uint8)
        preds[i] = pred
        tp = float((pred * gt).sum()); fp = float((pred * (1 - gt)).sum()); fn = float(((1 - pred) * gt).sum())
        s = 1e-6
        prec = tp/(tp+fp+s); rec = tp/(tp+fn+s)
        f1 = 2*prec*rec/(prec+rec+s); iou = tp/(tp+fp+fn+s); dice = 2*tp/(2*tp+fp+fn+s)
        bp, br, bf1, assd, hd95 = boundary_scores(pred, gt)
        rows.append(dict(model=key, stem=stem, patient_id=patient_of(stem),
                         tumour_present=int(gt.sum() > 0), gt_pixels=int(gt.sum()), pred_pixels=int(pred.sum()),
                         lesion_area=lesion_area(cfg, stem), tp=tp, fp=fp, fn=fn,
                         iou=iou, precision=prec, recall=rec, f1=f1, dice=dice,
                         bprec2=bp, brec2=br, bf1_2=bf1, assd=assd, hd95=hd95))
    print(f"  [{key}] {len(stems)} slices on {dev} in {time.time()-t0:.0f}s")
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return rows, np.packbits(preds)

def run_classical(cfg, stems):
    from models import ClassicalDetectors
    det = ClassicalDetectors(); pp = cfg["preprocessing"]; sz = cfg["dataset"]["image_size"]
    out = {}
    for name in ["canny", "sobel", "laplacian"]:
        rows, preds = [], np.zeros((len(stems), sz, sz), np.uint8)
        for i, stem in enumerate(stems):
            image = np.load(Path(cfg["paths"]["processed_data"]) / f"{stem}.npy")
            gt    = (np.load(Path(cfg["paths"]["edge_maps"]) / f"{stem}.npy") > 0.5).astype(np.uint8)
            if name == "canny":   pred = det.canny(image, pp["canny_low"], pp["canny_high"])
            elif name == "sobel": pred = det.sobel(image)
            else:                 pred = det.laplacian(image)
            pred = (np.asarray(pred) > 0.5).astype(np.uint8)
            preds[i] = pred
            tp=float((pred*gt).sum()); fp=float((pred*(1-gt)).sum()); fn=float(((1-pred)*gt).sum()); s=1e-6
            prec=tp/(tp+fp+s); rec=tp/(tp+fn+s); f1=2*prec*rec/(prec+rec+s); iou=tp/(tp+fp+fn+s); dice=2*tp/(2*tp+fp+fn+s)
            bp,br,bf1,assd,hd95 = boundary_scores(pred, gt)
            rows.append(dict(model=name, stem=stem, patient_id=patient_of(stem),
                             tumour_present=int(gt.sum()>0), gt_pixels=int(gt.sum()), pred_pixels=int(pred.sum()),
                             lesion_area=lesion_area(cfg, stem), tp=tp, fp=fp, fn=fn,
                             iou=iou, precision=prec, recall=rec, f1=f1, dice=dice,
                             bprec2=bp, brec2=br, bf1_2=bf1, assd=assd, hd95=hd95))
        out[name] = (rows, np.packbits(preds))
        print(f"  [{name}] {len(stems)} slices")
    return out

def main(a):
    import yaml, csv
    cfg = yaml.safe_load(open(a.config))
    main_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Export on {main_dev} | torch {torch.__version__}")
    stems = load_stems(str(Path(cfg["paths"]["processed_data"]) / "test.txt"))
    print(f"{len(stems)} test slices")
    all_rows, packed, shape = [], {}, (len(stems), cfg["dataset"]["image_size"], cfg["dataset"]["image_size"])

    cl = run_classical(cfg, stems)
    for name,(rows,pk) in cl.items(): all_rows += rows; packed[name] = pk
    for key, builder, three in model_specs():
        try:
            rows, pk = run_model(key, builder, three, cfg, stems, main_dev)
            all_rows += rows; packed[key] = pk
        except Exception as e:
            print(f"  [{key}] SKIPPED: {e}")

    rd = Path(cfg["paths"]["results"]); rd.mkdir(parents=True, exist_ok=True)
    cols = ["model","stem","patient_id","tumour_present","gt_pixels","pred_pixels","lesion_area",
            "tp","fp","fn","iou","precision","recall","f1","dice","bprec2","brec2","bf1_2","assd","hd95"]
    with open(rd / "per_slice_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in all_rows: w.writerow(r)
    np.savez_compressed(rd / "predictions.npz", stems=np.array(stems), shape=np.array(shape), **packed)
    n_tp = sum(1 for r in all_rows if r["model"]=="dbat_bwfd" and r["tumour_present"]==1)
    models = sorted({r["model"] for r in all_rows})
    import json as _json
    _json.dump(dict(threshold=cfg["evaluation"]["threshold"], n_slices=len(stems),
                    n_tumour_present=n_tp, models=models, torch=torch.__version__,
                    cuda=torch.cuda.is_available(), tol_px=TOL),
               open(rd / "export_manifest.json", "w"), indent=2)
    print("\nDONE ->", rd / "per_slice_metrics.csv")
    print("        ", rd / "predictions.npz")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); main(ap.parse_args())
