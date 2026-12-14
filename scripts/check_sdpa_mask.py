# 对比 model_minimind.py.bak(旧) 与 model_minimind.py(新) 在带 padding 的 batch 上的输出/梯度/生成/显存
# 用法(在 minimind 根目录): python scripts/check_sdpa_mask.py [--weight out/dpo_768.pth]
import argparse, importlib.util, importlib.machinery, os, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_mod(name, path):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def build(mod, sd, dev):
    torch.manual_seed(0)
    m = mod.MiniMindForCausalLM(mod.MiniMindConfig(hidden_size=768, num_hidden_layers=8)).to(dev)
    if sd is not None: m.load_state_dict(sd, strict=False)
    return m.eval()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", default=os.path.join(ROOT, "out", "dpo_768.pth"))
    ap.add_argument("--mem_bs", type=int, default=4)
    ap.add_argument("--mem_len", type=int, default=1024)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    old = load_mod("mm_old", os.path.join(ROOT, "model", "model_minimind.py.bak"))
    new = load_mod("mm_new", os.path.join(ROOT, "model", "model_minimind.py"))
    sd = torch.load(a.weight, map_location=dev) if os.path.exists(a.weight) else None
    print("weights:", a.weight if sd is not None else "random init", "| device:", dev, "| torch", torch.__version__)
    mo, mn = build(old, sd, dev), build(new, sd, dev)
    if sd is None: mn.load_state_dict(mo.state_dict())

    # 左 padding 行、右 padding 行、无 padding 行混在一起
    B, L = 4, 64
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, 6400, (B, L), generator=g).to(dev)
    mask = torch.ones(B, L, dtype=torch.long, device=dev)
    mask[0, :20] = 0; mask[1, -15:] = 0; mask[2, :5] = 0; mask[2, -5:] = 0
    ids = ids.masked_fill(mask == 0, 0)
    valid = mask.bool()

    # 1) 前向 logits + 2) 梯度
    mo.train(); mn.train()  # dropout=0，train() 只为走训练分支
    lo = mo(ids, attention_mask=mask).logits; ln = mn(ids, attention_mask=mask).logits
    print("NaN in new logits:", torch.isnan(ln).any().item())
    print("max |dlogits| on valid tokens: %.3e" % (lo[valid] - ln[valid]).abs().max().item())
    lo[valid].float().logsumexp(-1).mean().backward(); ln[valid].float().logsumexp(-1).mean().backward()
    gd = max((po.grad - pn.grad).abs().max().item() for po, pn in zip(mo.parameters(), mn.parameters()) if po.grad is not None)
    print("max |dgrad|: %.3e" % gd)
    mo.zero_grad(set_to_none=True); mn.zero_grad(set_to_none=True); mo.eval(); mn.eval()

    # 3) 左 padding 的 KV cache 贪心生成
    with torch.no_grad():
        p_mask = mask.clone(); p_mask[1] = 1; p_mask[2, -5:] = 1  # 生成时只用左 padding
        go = mo.generate(ids, attention_mask=p_mask, max_new_tokens=32, do_sample=False)
        gn = mn.generate(ids, attention_mask=p_mask, max_new_tokens=32, do_sample=False)
    go = go["generated_ids"] if isinstance(go, dict) else go; gn = gn["generated_ids"] if isinstance(gn, dict) else gn
    print("greedy generate identical:", torch.equal(go, gn))

    # 4) 显存：bf16 autocast 下一次 forward+backward 的峰值
    if dev == "cuda":
        ids = torch.randint(3, 6400, (a.mem_bs, a.mem_len), device=dev)
        m2 = torch.ones_like(ids); m2[:, : a.mem_len // 4] = 0
        for name, m in (("old", mo), ("new", mn)):
            m.train(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m(ids, attention_mask=m2).logits.float().mean().backward()
            torch.cuda.synchronize()
            print("%s peak mem (bs=%d, L=%d): %.2f GB" % (name, a.mem_bs, a.mem_len, torch.cuda.max_memory_allocated() / 2**30))
            m.zero_grad(set_to_none=True)

if __name__ == "__main__":
    main()
