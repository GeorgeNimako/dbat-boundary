"""
measure_efficiency.py
Measures parameters, FLOPs, peak VRAM, and inference time for each model,
on the actual RTX 5050, for Table 4.5 (Computational Efficiency).

Run:  python measure_efficiency.py --config config.yaml
"""
import argparse, time, yaml
import torch
from dbat import build_dbat
from models import build_model

def count_params(m):
    return sum(p.numel() for p in m.parameters())

def measure_flops(model, inp):
    # Try thop (most common). pip install thop  if missing.
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(inp,), verbose=False)
        return flops  # MACs; multiply by 2 for FLOPs if you prefer that convention
    except Exception as e:
        return None

@torch.no_grad()
def measure_inference(model, inp, device, warmup=10, runs=50):
    model.eval()
    for _ in range(warmup):
        _ = model(inp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(inp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / runs * 1000.0  # ms per forward pass (batch size = inp.shape[0])

@torch.no_grad()
def measure_peak_mem(model, inp, device):
    if device.type != "cuda":
        return None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    model.eval()
    _ = model(inp)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1024**3  # GB (reserved = what had to fit)

def build_any(cfg, key, device):
    if key in ("dbat_bwfd", "dbat_combined"):
        return build_dbat(cfg).to(device)
    return build_model(cfg, key).to(device)

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH = args.batch  # match your training/eval batch (default 1 for inference-time reporting)

    models = [
        ("U-Net",            "unet",          1),  # 1-channel input
        ("Swin-Tiny",        "swin",          3),
        ("Hybrid",           "hybrid",        3),
        ("DBAT+BCE+Dice",    "dbat_combined", 3),
        ("DBAT+BWFD",        "dbat_bwfd",     3),
    ]

    print(f"\nDevice: {torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}")
    print(f"Batch size for timing/memory: {BATCH}\n")
    print(f"{'Model':<16}{'Params(M)':>11}{'GFLOPs':>10}{'Peak GB':>10}{'ms/img':>10}")
    print("-"*57)

    for name, key, ch in models:
        try:
            m = build_any(cfg, key, device)
            inp = torch.randn(BATCH, ch, 224, 224, device=device)
            params = count_params(m) / 1e6
            macs = measure_flops(m, inp)
            gflops = (macs * 2 / 1e9 / BATCH) if macs else None   # 2*MACs = FLOPs, per image
            mem = measure_peak_mem(m, inp, device)
            ms = measure_inference(m, inp, device) / BATCH
            gf = f"{gflops:.2f}" if gflops is not None else "n/a*"
            mg = f"{mem:.2f}" if mem is not None else "n/a"
            print(f"{name:<16}{params:>11.2f}{gf:>10}{mg:>10}{ms:>10.2f}")
            del m, inp
            if device.type=="cuda": torch.cuda.empty_cache()
        except Exception as e:
            print(f"{name:<16}  ERROR: {e}")

    print("\n* If GFLOPs shows n/a, install thop:  pip install thop")
    print("Peak GB = torch.cuda.max_memory_reserved (memory that had to fit in VRAM)")
    print("ms/img  = mean forward-pass time per image over 50 runs after 10 warmup")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--batch", type=int, default=1, help="1 for per-image inference timing")
    main(ap.parse_args())
