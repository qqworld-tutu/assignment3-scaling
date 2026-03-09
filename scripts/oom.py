import csv, requests

BASE_URL="http://localhost:8000"   # 改
API_KEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIbWebGgO5g14QhafSqnoPTkjnPS83qrMWDd1HlhjDbm 2300010617@stu.pku.edu.cn"                       # 改

d_models=[512,640,768,896,1024]
layers=[8,10,12,16,20,24]
probe_flops=int(1e13)  # 最省预算
lr=1e-4
bs=128

def heads_for_d(d):
    h=max(2, d//64)     # 尽量保持 head_dim≈64
    return min(16, h)

rows=[]
best=None

for d in d_models:
    h=heads_for_d(d)
    if d % h != 0:
        continue
    for L in layers:
        cfg={
            "d_model":d, "num_layers":L, "num_heads":h,
            "batch_size":bs, "learning_rate":lr,
            "train_flops":probe_flops, "api_key":API_KEY
        }
        out=requests.get(f"{BASE_URL}/loss", params=cfg, timeout=120).json()
        ok=("loss" in out)
        msg=out.get("message","")
        N=12*L*(d**2)
        rows.append({"d_model":d,"num_layers":L,"num_heads":h,"N":N,"ok":ok,"resp":str(out)})
        print(d,L,h,N,"OK" if ok else f"FAIL: {msg}")
        if ok and (best is None or N>best["N"]):
            best={"d_model":d,"num_layers":L,"num_heads":h,"N":N}
        if (not ok) :
            break  # 同 d 下继续加 layer 通常只会更差，直接 break

with open("feasibility_probe.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["d_model","num_layers","num_heads","N","ok","resp"])
    w.writeheader(); w.writerows(rows)

print("best_feasible =",best)
print("saved feasibility_probe.csv")