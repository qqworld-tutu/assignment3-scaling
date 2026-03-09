import requests, csv


BASE_URL="http://localhost:8000"   # 改
API_KEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIbWebGgO5g14QhafSqnoPTkjnPS83qrMWDd1HlhjDbm 2300010617@stu.pku.edu.cn"                    # 改


base = {"d_model":768,"num_layers":10,"num_heads":12,"batch_size":128,"train_flops":int(1e16),"api_key":API_KEY}
lrs = [1e-4,2e-4,4e-4,8e-4,1e-3]

rows = []
for lr in lrs:
    cfg={**base,"learning_rate":lr}
    out=requests.get(f"{BASE_URL}/loss",params=cfg,timeout=120).json()
    print("lr",lr,out)
    rows.append({"lr":lr,"out":out})

best=min([r for r in rows if "loss" in r["out"]], key=lambda x:x["out"]["loss"])
print("BEST_LR =",best["lr"],"loss=",best["out"]["loss"])