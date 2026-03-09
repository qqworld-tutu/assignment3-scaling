import requests, json
from pathlib import Path


BASE_URL="http://localhost:8000"   # 改
API_KEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIbWebGgO5g14QhafSqnoPTkjnPS83qrMWDd1HlhjDbm 2300010617@stu.pku.edu.cn" 
BEST_LR=4e-4

# models = [
#     # {"d_model":512, "num_layers":10, "num_heads":8},    # N=31,457,280
#     {"d_model":512, "num_layers":20, "num_heads":8},    # N=62,914,560
#     {"d_model":768, "num_layers":12, "num_heads":12},   # N=84,934,656
#     {"d_model":1024,"num_layers":10, "num_heads":16},   # N=125,829,120
# ]
# budgets = [int(3e16), int(1e17), int(3e17)]

models = [
    {"d_model":384, "num_layers":12, "num_heads":6},
    {"d_model":512, "num_layers":10, "num_heads":8},
    {"d_model":640, "num_layers":10, "num_heads":10},
    {"d_model":768, "num_layers":8,  "num_heads":12},
]
budgets = [int(1e16), int(3e16), int(1e17), int(3e17)]

rows = []
for C in budgets:
    for m in models:
        cfg = {
            **m, "batch_size":128, "learning_rate":BEST_LR,
            "train_flops":C, "api_key":API_KEY
        }
        out = requests.get(f"{BASE_URL}/loss", params=cfg, timeout=120).json()
        print("C=", C, m, out)
        if "loss" in out:
            N = 12 * m["num_layers"] * (m["d_model"] ** 2)
            rows.append({
                "parameters": N,
                "compute_budget": float(C),
                "final_loss": float(out["loss"]),
                **m, "batch_size":128, "learning_rate":BEST_LR
            })

Path("data").mkdir(exist_ok=True)
with open("/home/stu2300010617/assignment3_data/data/isoflops_curves_main_exp.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
print("saved:", len(rows), "rows")