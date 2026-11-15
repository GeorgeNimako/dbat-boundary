import glob, yaml, os

for f in sorted(glob.glob(r"C:\Users\kofyf\Documents\thesis_project\wandb\*\files\config.yaml")):
    run = f.split("run-")[1].split("\\")[0]
    try:
        cfg = yaml.safe_load(open(f, encoding="utf-8"))
    except Exception as e:
        print(run, "->", e); continue
    # WandB nests actual values under 'value'
    def find(d, keys):
        out = {}
        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if any(t in str(k).lower() for t in keys):
                        out[k] = v.get("value", v) if isinstance(v, dict) else v
                    walk(v)
            elif isinstance(x, list):
                for i in x: walk(i)
        walk(d); return out
    loss = find(cfg, ["loss", "weight", "gamma", "boundary", "dice", "focal", "dilation", "bce"])
    print(f"\n=== {run} ===")
    for k, v in loss.items():
        print(f"  {k}: {v}")