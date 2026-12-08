"""
gradients_lab.py  --  hands-on companion to the lesson
"Gradients: from z = 2w to BubblSpace MoE-0.9B-A0.2B"

Run it from the root of the bubblspace-MoE-0.9B-A0.2B repo, with Python 3.10 or
newer (tested with 3.11) and PyTorch:

    PYTHONPATH=. python3 lab/gradients_lab.py           # all labs
    PYTHONPATH=. python3 lab/gradients_lab.py 3 6       # only labs 3 and 6
    PYTHONPATH=. python3 lab/gradients_lab.py --json    # also write lab_results.json

Labs 1-5 and 8-9 need only PyTorch. Labs 6, 7, 10, 11 and 12 import the real
BubblSpace modules (src/model/...), so they check the lesson against the
code that trained the model. PYTHONPATH=. lets Python find src/, and running
from the repo root lets lab 11 find configs/base.yaml. Everything runs on CPU
in well under a minute.

Lab 12 has an optional part B that measures the published model. It runs only
when BUBBL_WEIGHTS points to a downloaded model.safetensors (3.7 GB, about 6 GB
of RAM, needs `pip install safetensors tokenizers`):

    BUBBL_WEIGHTS=/path/to/model.safetensors PYTHONPATH=. python3 lab/gradients_lab.py 12

Python version: the model code uses `X | None` type hints, which need Python
3.10+. macOS's built-in python3 (/usr/bin/python3) is 3.9 and fails in labs 10
and 11 with "TypeError: unsupported operand type(s) for |". Check with
`python3 --version`; if it says 3.9, call a newer one directly, e.g. a pyenv
install: PYTHONPATH=. ~/.pyenv/versions/3.11.1/bin/python3 lab/gradients_lab.py
"""
import json
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
RESULTS = {}


def header(n, title):
    torch.manual_seed(0)          # every lab gives the same numbers, alone or in sequence
    print(f"\n{'=' * 72}\nLAB {n}: {title}\n{'=' * 72}")


# ---------------------------------------------------------------- LAB 1
def lab1():
    header(1, "one weight, three stages: z = 2w, a = z^2, L = (a - 10)^2")
    w = 1.0
    # forward pass: compute and SAVE every intermediate value
    z = 2 * w
    a = z ** 2
    L = (a - 10) ** 2
    print(f"forward : w={w}  z={z}  a={a}  L={L}")

    # backward pass: start at the loss, multiply local derivatives
    dL_da = 2 * (a - 10)      # local derivative of the loss stage
    da_dz = 2 * z             # local derivative of the activation stage
    dz_dw = 2.0               # local derivative of the linear stage
    dL_dz = dL_da * da_dz     # reuse dL/da
    dL_dw = dL_dz * dz_dw     # reuse dL/dz
    print(f"backward: dL/da={dL_da}  dL/dz={dL_dz}  dL/dw={dL_dw}")

    # check 1: the nudge test (finite difference)
    f = lambda w: ((2 * w) ** 2 - 10) ** 2
    for h in (1e-1, 1e-3, 1e-5):
        print(f"  nudge h={h:<7} (L(w+h)-L(w-h))/2h = {(f(w + h) - f(w - h)) / (2 * h):.6f}")

    # check 2: PyTorch autograd builds the same graph and walks it backward
    wt = torch.tensor(1.0, requires_grad=True)
    zt = 2 * wt
    at = zt ** 2
    Lt = (at - 10) ** 2
    zt.retain_grad(); at.retain_grad()
    Lt.backward()
    print(f"autograd: dL/da={at.grad.item()}  dL/dz={zt.grad.item()}  dL/dw={wt.grad.item()}")
    RESULTS["lab1"] = dict(z=z, a=a, L=L, dL_da=dL_da, dL_dz=dL_dz, dL_dw=dL_dw)


# ---------------------------------------------------------------- LAB 2
def toy_descent(lr, clip=None, steps=40, w0=1.0):
    f = lambda w: (4 * w * w - 10) ** 2
    g = lambda w: 16 * w * (4 * w * w - 10)
    w, hist = w0, []
    for _ in range(steps):
        grad = g(w)
        raw = grad
        if clip is not None and abs(grad) > clip:
            grad = grad * clip / abs(grad)        # same rule as clip_grad_norm_
        hist.append(dict(w=w, L=f(w), grad=raw))
        w = w - lr * grad
        if not math.isfinite(w) or abs(w) > 1e30:
            hist.append(dict(w=float("inf"), L=float("inf"), grad=float("inf")))
            break
    return hist


def lab2():
    header(2, "the same toy model, trained: stable, exploding, clipped")
    print("L(w) = (4w^2 - 10)^2, minimum at w = sqrt(2.5) = 1.5811, start at w = 1 (gradient -96)")
    runs = {
        "lr=0.005": toy_descent(0.005),
        "lr=0.05": toy_descent(0.05),
        "lr=0.05 + clip 1.0": toy_descent(0.05, clip=1.0),
    }
    for name, h in runs.items():
        print(f"\n{name}")
        for i, s in enumerate(h[:6]):
            print(f"  step {i}: w={s['w']:<14.6g} L={s['L']:<14.6g} grad={s['grad']:.6g}")
        last = h[-1]
        print(f"  ... step {len(h) - 1}: w={last['w']:.6g} L={last['L']:.6g}")
    RESULTS["lab2"] = {k: [(s["w"], s["L"], s["grad"]) for s in v] for k, v in runs.items()}


# ---------------------------------------------------------------- LAB 3
def lab3():
    header(3, "SiLU / Swish derivative: y + x*y*(1 - y) with y = sigmoid(x)")
    x = torch.linspace(-6, 6, 13, dtype=torch.float64, requires_grad=True)
    out = x * torch.sigmoid(x)
    out.sum().backward()
    y = torch.sigmoid(x.detach())
    manual = y + x.detach() * y * (1 - y)
    print("max |manual - autograd| =", (manual - x.grad).abs().max().item())
    print("derivative at x = -6, -1.278, 0, 6:",
          [round(float(torch.sigmoid(t) + t * torch.sigmoid(t) * (1 - torch.sigmoid(t))), 4)
           for t in torch.tensor([-6.0, -1.278, 0.0, 6.0], dtype=torch.float64)])
    RESULTS["lab3"] = (manual - x.grad).abs().max().item()


# ---------------------------------------------------------------- LAB 4
def lab4():
    header(4, "the handwritten MLP derivation, at BubblSpace expert size (1024 -> 256 -> 1024)")
    N, d, h = 32, 1024, 256
    dt = torch.float64
    X = torch.randn(N, d, dtype=dt, requires_grad=True)
    Wg = (0.02 * torch.randn(d, h, dtype=dt)).requires_grad_()
    Wu = (0.02 * torch.randn(d, h, dtype=dt)).requires_grad_()
    Wd = (0.02 * torch.randn(h, d, dtype=dt)).requires_grad_()

    # forward, one operation per line (this IS the computational graph)
    G = X @ Wg                 # (N, h)   gate projection
    U = X @ Wu                 # (N, h)   up projection
    Z = F.silu(G)              # (N, h)   activation
    M = Z * U                  # (N, h)   element-wise multiply
    D = M @ Wd                 # (N, d)   down projection
    dD = torch.randn(N, d, dtype=dt)   # stands in for the upstream gradient dC/dD
    C = (D * dD).sum()                 # a scalar cost whose gradient wrt D is exactly dD
    C.backward()

    # backward by hand. dD is the upstream gradient "we already have".
    with torch.no_grad():
        dWd = M.T @ dD                         # (h, d)   dC/dW_down = M^T dD
        dM = dD @ Wd.T                         # (N, h)
        dZ = dM * U                            # element-wise: the OTHER factor
        dU = dM * Z
        y = torch.sigmoid(G)
        dG = dZ * (y + G * y * (1 - y))        # f'(G)
        dWu = X.T @ dU                         # (d, h)
        dWg = X.T @ dG                         # (d, h)
        dX = dU @ Wu.T + dG @ Wg.T             # two branches -> SUM

    errs = {
        "dW_down": (dWd - Wd.grad).abs().max().item(),
        "dW_up": (dWu - Wu.grad).abs().max().item(),
        "dW_gate": (dWg - Wg.grad).abs().max().item(),
        "dX": (dX - X.grad).abs().max().item(),
    }
    shapes = {"dW_down": tuple(dWd.shape), "dW_up": tuple(dWu.shape),
              "dW_gate": tuple(dWg.shape), "dX": tuple(dX.shape)}
    for k in errs:
        print(f"  {k:8s} shape {str(shapes[k]):12s} max |manual - autograd| = {errs[k]:.2e}")
    RESULTS["lab4"] = errs


# ---------------------------------------------------------------- LAB 5
def rmsnorm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def lab5():
    header(5, "what eps does inside RMSNorm (forward AND backward)")
    d = 1024
    base = torch.randn(d, dtype=torch.float64)
    target = torch.randn(d, dtype=torch.float64)
    rows = []
    print(f"{'input RMS':>10} | {'eps':>7} | {'output RMS':>10} | {'grad norm wrt x':>16}")
    for scale in (1.0, 1e-2, 1e-4, 1e-6, 0.0):
        for eps in (0.0, 1e-6, 1e-5):
            x = (base * scale).clone().requires_grad_()
            out = rmsnorm(x, eps)
            (out * target).sum().backward()
            o = out.detach().pow(2).mean().sqrt().item()
            g = x.grad.norm().item()
            rows.append((scale, eps, o, g))
            print(f"{scale:>10.0e} | {eps:>7.0e} | {o:>10.4g} | {g:>16.4g}")
    RESULTS["lab5"] = rows

    # the backward formula written out: dx = r*dy - x * r^3 * (x . dy) / n,  r = 1/sqrt(mean(x^2)+eps)
    x = base.clone().requires_grad_()
    (rmsnorm(x, 1e-6) * target).sum().backward()
    r = torch.rsqrt(base.pow(2).mean() + 1e-6)
    manual = r * target - base * r ** 3 * (base * target).sum() / d
    print(f"\nmanual RMSNorm backward vs autograd: max diff {(manual - x.grad).abs().max().item():.2e}")

    print("\nwhy norm.py does x.float() first:")
    one_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    print("  bf16: 1.0 + 1e-6 == 1.0 ?", bool((one_bf16 + 1e-6) == one_bf16))
    tiny = torch.tensor(1e-3, dtype=torch.bfloat16)
    print("  bf16: (1e-3)^2 + 1e-6 =", float(tiny * tiny + 1e-6), " (fp32 gives",
          float(torch.tensor(1e-3) ** 2 + 1e-6), ")")
    print("  smallest step next to 1.0: bf16", 2.0 ** -7, " fp32", 2.0 ** -23)

    # scale invariance: multiply the input by c, the gradient shrinks by 1/c
    x = base.clone().requires_grad_()
    (rmsnorm(x, 1e-6) * target).sum().backward()
    g1 = x.grad.norm().item()
    x10 = (base * 10).clone().requires_grad_()
    (rmsnorm(x10, 1e-6) * target).sum().backward()
    g10 = x10.grad.norm().item()
    print(f"\nscale invariance: grad norm at x = {g1:.4f}, at 10x = {g10:.4f}, ratio = {g1 / g10:.3f}")
    print(f"gradient is orthogonal to x: cos(grad, x) = "
          f"{F.cosine_similarity(x.grad, base, dim=0).item():.2e}")
    RESULTS["lab5_scale"] = (g1, g10)


# ---------------------------------------------------------------- LAB 6
def lab6():
    header(6, "RoPE: the backward pass is the same kernel with a minus sign")
    from src.model.rope import _rotate_half, apply_rope, precompute_rope
    cos, sin = precompute_rope(head_dim=64, max_seq_len=128, theta=10000.0, dtype=torch.float64)
    q = torch.randn(2, 16, 128, 64, dtype=torch.float64, requires_grad=True)   # (bsz, heads, seq, head_dim)
    y = apply_rope(q, cos, sin)
    dY = torch.randn_like(y)                    # upstream gradient
    (y * dY).sum().backward()
    c2, s2 = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
    manual = dY * c2 - _rotate_half(dY * s2)    # forward is  x*cos + rotate_half(x)*sin
    err = (manual - q.grad).abs().max().item()
    print("max |manual - autograd| =", err)
    print("apply_rope(dY, cos, -sin) gives the same thing:",
          (apply_rope(dY, cos, -sin) - q.grad).abs().max().item())
    print("RoPE keeps vector length: |y| / |q| =", (y.norm() / q.norm()).item(),
          "  and gradient length: |dq| / |dY| =", (q.grad.norm() / dY.norm()).item())
    RESULTS["lab6"] = err


# ---------------------------------------------------------------- LAB 7
def lab7():
    header(7, "QK-norm puts a ceiling on attention logits (so softmax cannot saturate)")
    from src.model.norm import ZeroCenteredRMSNorm
    hd = 64
    norm = ZeroCenteredRMSNorm(hd)
    big = 0.0
    for scale in (0.01, 1.0, 100.0):
        q = norm(torch.randn(4096, hd) * scale)
        k = norm(torch.randn(4096, hd) * scale)
        logits = (q @ k.T) / hd ** 0.5
        self_logit = ((q * q).sum(-1) / hd ** 0.5).max().item()
        print(f"  input scale {scale:>6}: |q| = {q.norm(dim=-1).mean():.3f}  "
              f"max |logit| over 16.7M random pairs = {logits.abs().max():.3f}  "
              f"q.q/sqrt(d) = {self_logit:.3f}")
        big = max(big, self_logit)
    print("  ceiling = head_dim / sqrt(head_dim) = sqrt(64) = 8  (with w = 0)")
    # saturation -> vanishing: gradient through softmax for a peaked row
    for top in (2.0, 8.0, 30.0, 100.0):
        s = torch.zeros(16, dtype=torch.float64); s[0] = top
        s.requires_grad_()
        p = F.softmax(s, dim=-1)
        (p * torch.arange(16, dtype=torch.float64)).sum().backward()
        print(f"  top logit {top:>5}: p_max = {p[0].item():.6f}  |d out / d logits| = {s.grad.norm().item():.3e}")
    RESULTS["lab7"] = big


# ---------------------------------------------------------------- LAB 8
class Plain(nn.Module):
    def __init__(self, d, depth, act, gain=1.0):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(depth)])
        for l in self.layers:
            nn.init.normal_(l.weight, std=gain / d ** 0.5)
        self.act = act

    def forward(self, x):
        self.acts = []
        for l in self.layers:
            x.retain_grad(); self.acts.append(x)
            x = self.act(l(x))
        return x


class PreNormResidual(nn.Module):
    def __init__(self, d, depth, act):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(depth)])
        for l in self.layers:
            nn.init.normal_(l.weight, std=1.0 / d ** 0.5 / math.sqrt(2 * depth))  # depth-scaled, like init.py
        self.act = act

    def forward(self, x):
        self.acts = []
        for l in self.layers:
            x.retain_grad(); self.acts.append(x)
            x = x + self.act(l(rmsnorm(x, 1e-6)))          # x + F(norm(x))
        return x


def layer_grad_norms(model, d, depth):
    torch.manual_seed(1)
    x = torch.randn(64, d, requires_grad=True)
    out = model(x)
    (out * torch.randn_like(out)).sum().backward()
    return [a.grad.norm().item() for a in model.acts]


def lab8():
    header(8, "vanishing gradients: same depth, three designs")
    d, depth = 256, 32
    torch.manual_seed(0)
    runs = {
        "plain, sigmoid": layer_grad_norms(Plain(d, depth, torch.sigmoid), d, depth),
        "plain, SiLU": layer_grad_norms(Plain(d, depth, F.silu), d, depth),
        "pre-norm + residual, SiLU": layer_grad_norms(PreNormResidual(d, depth, F.silu), d, depth),
    }
    print(f"gradient norm arriving at the INPUT of layer k (depth {depth}, width {d})")
    print(f"{'layer':>6} | " + " | ".join(f"{n:>26}" for n in runs))
    for k in (31, 24, 16, 8, 0):
        print(f"{k + 1:>6} | " + " | ".join(f"{runs[n][k]:>26.3e}" for n in runs))
    for n, v in runs.items():
        print(f"  {n}: layer 1 / layer {depth} = {v[0] / v[-1]:.3e}")
    RESULTS["lab8"] = runs


# ---------------------------------------------------------------- LAB 9
def lab9():
    header(9, "exploding gradients, and what clip_grad_norm_ actually does")
    d, depth = 256, 32
    runs = {}
    for gain in (1.0, 1.5, 2.0):
        torch.manual_seed(0)
        m = Plain(d, depth, lambda t: t, gain=gain)       # linear layers, weight scale = gain
        runs[f"gain {gain}"] = layer_grad_norms(m, d, depth)
    print(f"{'layer':>6} | " + " | ".join(f"{n:>12}" for n in runs))
    for k in (31, 24, 16, 8, 0):
        print(f"{k + 1:>6} | " + " | ".join(f"{runs[n][k]:>12.3e}" for n in runs))
    RESULTS["lab9"] = runs

    torch.manual_seed(0)
    m = Plain(d, depth, lambda t: t, gain=1.5)
    x = torch.randn(64, d)
    out = m(x.requires_grad_())
    (out * torch.randn_like(out)).sum().backward()
    per_layer = [l.weight.grad.norm().item() for l in m.layers]
    total = math.sqrt(sum(g * g for g in per_layer))
    returned = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()
    after = [l.weight.grad.norm().item() for l in m.layers]
    total_after = math.sqrt(sum(g * g for g in after))
    print(f"\nglobal grad norm before clip = {total:.4e} (clip_grad_norm_ returns {returned:.4e})")
    print(f"scale factor = 1.0 / {total:.4e} = {1.0 / total:.3e}")
    print(f"global grad norm after clip  = {total_after:.6f}")
    print(f"direction unchanged: layer1/layer32 ratio before {per_layer[0] / per_layer[-1]:.4e}, "
          f"after {after[0] / after[-1]:.4e}")
    RESULTS["lab9_clip"] = dict(before=total, after=total_after)


# ---------------------------------------------------------------- LAB 10
def tiny_cfg():
    from src.config import AttentionConfig, InitConfig, ModelConfig, MoEConfig
    return ModelConfig(
        n_layers=4, d_model=64, vocab_size=512, tie_embeddings=True, max_seq_len=64, norm_eps=1e-6,
        attention=AttentionConfig(n_heads=4, head_dim=16, n_kv_heads=2, qk_norm=True,
                                  rope_theta=10000.0, output_gate=True, bias=False),
        moe=MoEConfig(n_experts=8, top_k=2, expert_hidden=32, activation="silu", router_init_std=0.02,
                      backend="fallback", load_balance_coef=0.01, router_z_loss_coef=0.001),
        init=InitConfig(std=0.02),
    )


def lab10():
    header(10, "a tiny BubblSpace (real src/model code): where gradients go")
    from src.model.transformer import Transformer
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = Transformer(cfg)
    V = cfg.vocab_size

    # (a) loss at init is ln(vocab): the model knows nothing, every token equally likely
    idx = torch.randint(0, V, (8, 64)); tgt = torch.randint(0, V, (8, 64))
    logits, lb, zl, _ = model(idx)
    ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
    print(f"(a) cross-entropy at init = {ce.item():.4f}   ln({V}) = {math.log(V):.4f}")
    print(f"    full model: ln(49164 real tokens) = {math.log(49164):.4f}")

    # (b) gradient of the loss wrt logits is (p - onehot) / N
    lg = logits.detach().reshape(-1, V).clone().requires_grad_()
    F.cross_entropy(lg, tgt.reshape(-1)).backward()
    manual = (F.softmax(lg.detach(), -1) - F.one_hot(tgt.reshape(-1), V)) / lg.shape[0]
    print(f"(b) dL/dlogits == (p - onehot)/N : max diff {(manual - lg.grad).abs().max().item():.2e}")

    # (c) one token: only top_k of n_experts experts get any gradient
    model.zero_grad()
    one = torch.randint(0, V, (1, 1))
    lg1, lb1, z1, hard = model(one)
    F.cross_entropy(lg1.reshape(-1, V), torch.randint(0, V, (1,))).backward()
    for i, blk in enumerate(model.blocks):
        g = blk.moe.W_gate.grad                                  # (n_experts, d, hidden)
        nz = (g.flatten(1).abs().sum(1) > 0).nonzero().flatten().tolist()
        chosen = hard[i].nonzero().flatten().tolist()
        print(f"(c) layer {i}: routed to experts {chosen}, experts with non-zero W_gate.grad {nz}")

    # (d) tied embedding: gradient = input-lookup path + LM-head path, added
    model.zero_grad()
    loss = F.cross_entropy(model(idx)[0].reshape(-1, V), tgt.reshape(-1))
    loss.backward()
    g_tied = model.embed.weight.grad.clone()
    E_in = model.embed.weight.detach().clone().requires_grad_()
    E_out = model.embed.weight.detach().clone().requires_grad_()
    x = F.embedding(idx, E_in)
    cos, sin = model.rope_cos[:64], model.rope_sin[:64]
    for i, blk in enumerate(model.blocks):
        x, *_ = blk(x, cos, sin, None, i)
    lg2 = F.linear(model.final_norm(x), E_out)
    F.cross_entropy(lg2.reshape(-1, V), tgt.reshape(-1)).backward()
    print(f"(d) |grad via lookup| = {E_in.grad.norm().item():.4f}, |grad via LM head| = {E_out.grad.norm().item():.4f}")
    print(f"    tied grad == sum of the two: max diff {(g_tied - (E_in.grad + E_out.grad)).abs().max().item():.2e}")
    rows_touched = (E_in.grad.abs().sum(1) > 0).sum().item()
    print(f"    lookup path touches {rows_touched} of {V} rows (only tokens present in the batch); "
          f"LM-head path touches {(E_out.grad.abs().sum(1) > 0).sum().item()}")

    # (e) per-layer gradient norms and the global norm that train.py logs as grad_norm
    print("(e) gradient norm per parameter group at init:")
    groups = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        key = name.split(".")[1] + ":" + name.split(".")[-2 if name.endswith("weight") else -1] \
            if name.startswith("blocks") else name
        groups.setdefault(key, 0.0)
        groups[key] += p.grad.pow(2).sum().item()
    for i in range(cfg.n_layers):
        parts = {k.split(":")[1]: math.sqrt(v) for k, v in groups.items() if k.startswith(f"{i}:")}
        print(f"    layer {i}: " + "  ".join(f"{k}={v:.3f}" for k, v in sorted(parts.items())))
    total = math.sqrt(sum(p.grad.pow(2).sum().item() for p in model.parameters() if p.grad is not None))
    ret = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    print(f"    global grad norm = {total:.4f} (clip_grad_norm_ returned {ret:.4f}); "
          f"clip scale = {min(1.0, 1.0 / total):.4f}")

    # (f) gradient accumulation: 4 micro-batches of (loss/4).backward() == one big batch
    model.zero_grad()
    xs = torch.randint(0, V, (8, 64)); ys = torch.randint(0, V, (8, 64))
    for j in range(4):
        l = F.cross_entropy(model(xs[2 * j:2 * j + 2])[0].reshape(-1, V), ys[2 * j:2 * j + 2].reshape(-1))
        (l / 4).backward()
    g_acc = model.blocks[0].attn.q_proj.weight.grad.clone()
    model.zero_grad()
    F.cross_entropy(model(xs)[0].reshape(-1, V), ys.reshape(-1)).backward()
    g_big = model.blocks[0].attn.q_proj.weight.grad
    print(f"(f) accumulated grads vs one big batch: max diff {(g_acc - g_big).abs().max().item():.2e}")
    RESULTS["lab10"] = dict(ce=ce.item(), ln_v=math.log(V), total=total)


# ---------------------------------------------------------------- LAB 11
def lab11():
    header(11, "counting total vs active parameters the torchfeather way, on BubblSpace")
    from src.config import load_config
    from src.model.transformer import Transformer
    cfg = load_config("configs/base.yaml")
    with torch.device("meta"):                    # shapes only, no memory
        model = Transformer(cfg.model)
    n = dict(embedding=0, router=0, experts=0, dense=0)
    for name, p in model.named_parameters():
        if name.startswith("embed"):
            n["embedding"] += p.numel(); n["dense"] += p.numel()
        elif "moe.router" in name:
            n["router"] += p.numel()
        elif "moe.W_" in name:                    # stacked expert tensors
            n["experts"] += p.numel()
        else:
            n["dense"] += p.numel()
    moe = cfg.model.moe
    sparse = n["router"] + n["experts"]
    sparse_active = n["router"] + n["experts"] * moe.top_k // moe.n_experts
    total = n["dense"] + sparse
    active = n["dense"] + sparse_active
    print(f"  embedding (tied with LM head) {n['embedding']:>13,}")
    print(f"  dense (embedding+attn+norms)  {n['dense']:>13,}")
    print(f"  routers                       {n['router']:>13,}")
    print(f"  experts                       {n['experts']:>13,}")
    print(f"  total                         {total:>13,}")
    print(f"  active = dense + routers + experts * {moe.top_k}/{moe.n_experts} = {active:,}")
    seq = cfg.model.max_seq_len
    a = cfg.model.attention
    flops = 6 * (n["dense"] - n["embedding"] + sparse_active) + 6 * cfg.model.n_layers * a.n_heads * a.head_dim * seq
    print(f"  torchfeather-style FLOPs/token at seq_len {seq}: {flops:,}  (6 = 2 forward + 4 backward)")
    RESULTS["lab11"] = dict(n, total=total, active=active, flops=flops)


# ---------------------------------------------------------------- LAB 12
def spread_stats(h):
    """h: (positions, d). How evenly is each vector's size spread over its d dimensions?
    participation = (sum h_i^2)^2 / sum h_i^4 : the number of dimensions that effectively
    carry the vector. d if all |h_i| are equal, 1 if a single dimension carries everything,
    about d/3 for bell-shaped (Gaussian) values."""
    sq = h.pow(2)
    part = (sq.sum(-1).pow(2) / sq.pow(2).sum(-1)).mean().item()
    per_dim = h.abs().mean(0)                                  # mean |h_i| of each dimension
    top = torch.topk(per_dim, 3)
    energy = sq.mean(0)
    top1_share = (energy.max() / energy.sum()).item()          # share of h's energy in the largest dimension
    return part, top, (per_dim.max() / per_dim.median()).item(), top1_share


def h_report(name, h, gains, E, targets=None):
    """Compare measured h with the estimate from the final norm's gains (1 + w) alone, then
    check how much of each logit is direction (cosine) and how much is row length."""
    d = h.shape[-1]
    measured = h.pow(2).mean(-1).sqrt()                        # RMS of h at each position
    estimate = gains.pow(2).mean().sqrt().item()               # assumes energy is spread evenly
    part, top, max_over_med, top1 = spread_stats(h)
    print(f"  [{name}]")
    print(f"    RMS of h: measured {measured.mean().item():.3f} (min {measured.min().item():.3f}, "
          f"max {measured.max().item():.3f})   estimate from gains alone {estimate:.3f}   "
          f"guaranteed range {gains.min().item():.3f} to {gains.max().item():.3f}")
    print(f"    length of h: {h.norm(dim=-1).mean().item():.2f}")
    print(f"    participation: {part:.0f} of {d} dimensions carry h  (even = {d}, bell-shaped = {d / 3:.0f}, one rogue dimension = 1)")
    print(f"    largest dimensions by mean |h_i|: {top.indices.tolist()} = {[round(v, 2) for v in top.values.tolist()]}; "
          f"largest / median = {max_over_med:.1f}; largest dimension holds {100 * top1:.1f}% of the energy")
    out = dict(rms_measured=measured.mean().item(), rms_estimate=estimate, participation=part,
               max_over_median=max_over_med, top1_share=top1)
    if E is not None:
        logits = h @ E.T                                       # (positions, vocab)
        row_len = E.norm(dim=-1)
        cos = logits / (h.norm(dim=-1, keepdim=True) * row_len)
        ident = (logits - h.norm(dim=-1, keepdim=True) * row_len * cos).abs().max().item()
        lc = torch.stack([torch.corrcoef(torch.stack([logits[i], cos[i]]))[0, 1] for i in range(len(h))]).mean().item()
        ll = torch.stack([torch.corrcoef(torch.stack([logits[i], row_len]))[0, 1] for i in range(len(h))]).mean().item()
        topc = cos.max(-1)
        print(f"    logit = |h| * |E[k]| * cos: max difference {ident:.1e}   row length |E[k]|: "
              f"min {row_len.min().item():.2f}, median {row_len.median().item():.2f}, max {row_len.max().item():.2f}")
        print(f"    across the vocabulary, correlation of the logit with the cosine {lc:+.3f}, with the row length {ll:+.3f}")
        print(f"    cosine between h and its top-scoring token: mean {topc.values.mean().item():.3f}")
        out.update(corr_logit_cos=lc, corr_logit_len=ll, top_cos=topc.values.mean().item())
        if targets is not None:
            ct = cos.gather(1, targets[:, None]).squeeze(1)
            rank1 = (logits.argmax(-1) == targets).float().mean().item()
            gap = (cos.max(-1).values - ct)[logits.argmax(-1) != targets]
            print(f"    cosine between h and the CORRECT next token: mean {ct.mean().item():.3f}; "
                  f"correct token ranked first at {100 * rank1:.0f}% of positions"
                  + (f"; when wrong, the winner's cosine is higher by {gap.mean().item():.3f} on average" if len(gap) else ""))
            out.update(cos_correct=ct.mean().item(), top1_acc=rank1)
    return out


LAB12_TEXT = (
    "The cat sat on the mat and looked out of the window. Outside, the rain had stopped and the "
    "street was quiet. A gradient tells you how much the loss changes when one weight changes. "
    "The capital of France is Paris, and the capital of India is New Delhi. In Python, a function "
    "is defined with the def keyword, and a list is written with square brackets. Water boils at "
    "one hundred degrees Celsius at sea level. She opened the book, read the first page, and smiled."
)


def lab12():
    header(12, "how big is h really, and how evenly is it spread? (estimate vs measurement)")
    import os
    from src.model.transformer import Transformer

    def final_h(model, idx):
        """Run the model and capture h = the output of final_norm (the vector the LM head reads)."""
        grabbed = {}
        hook = model.final_norm.register_forward_hook(lambda m, i, o: grabbed.update(h=o.detach()))
        with torch.no_grad():
            model(idx)
        hook.remove()
        return grabbed["h"].reshape(-1, grabbed["h"].shape[-1]).double()

    # ---- part A: the method, on a tiny BubblSpace built from the real src/model code ----------
    print("part A: tiny BubblSpace (4 layers, d = 64). The final norm's gains 1 + w are set to a")
    print("        spread of 2.35 to 4.43, the range read from the published model's final_norm.w.")
    cfg = tiny_cfg()
    model = Transformer(cfg).eval()
    with torch.no_grad():
        model.final_norm.w.copy_(torch.linspace(1.35, 3.43, cfg.d_model)[torch.randperm(cfg.d_model)])
    gains = (1 + model.final_norm.w.detach()).double()
    idx = torch.randint(0, cfg.vocab_size, (4, 64))
    E = model.embed.weight.detach().double()
    res = {"tiny": h_report("tiny model, ordinary input", final_h(model, idx), gains, E)}
    print("    (this tiny model is untrained: with a tied embedding, h still points mostly at the row of the")
    print("     token it just read, which is why the top cosine is near 1. A trained model is part B.)")

    # the same final norm, fed a vector with ONE oversized ("rogue") dimension, placed where the gain is largest
    x = torch.randn(256, cfg.d_model)
    j = int(gains.argmax())
    x[:, j] *= 30
    with torch.no_grad():
        h_rogue = model.final_norm(x).double()
    res["rogue"] = h_report(f"same norm, input with one rogue dimension (dim {j}, 30x)", h_rogue, gains, None)
    print("  reading: when the energy is spread evenly the estimate from the gains is close; when a")
    print("           few dimensions carry most of it, the measured RMS moves towards their gain.")

    # ---- part B: the published model, if its weights are on this machine ------------------------
    weights = os.environ.get("BUBBL_WEIGHTS")
    if not weights:
        print("\npart B not run: real weights not given. To measure the published model, download")
        print("  model.safetensors and training_config.yaml from")
        print("  huggingface.co/TheFireHacker/bubblspace-moe0.9b-a0.2b (3.7 GB) and run:")
        print("  BUBBL_WEIGHTS=/path/to/model.safetensors PYTHONPATH=. python3 lab/gradients_lab.py 12")
        print("  (needs: pip install safetensors tokenizers; about 6 GB of RAM; CPU is enough)")
        RESULTS["lab12"] = res
        return

    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from src.config import load_config
    beside = os.path.join(os.path.dirname(os.path.abspath(weights)), "training_config.yaml")
    cfg_path = os.environ.get("BUBBL_CONFIG") or (beside if os.path.exists(beside) else "configs/phase25b.yaml")
    print(f"\npart B: published weights {weights}\n        config {cfg_path}")
    rcfg = load_config(cfg_path)
    rcfg.model.moe.backend = "fallback"                        # plain matmuls, works on CPU
    rcfg.model.max_seq_len = 512                               # only sizes the RoPE table; the text is short
    real = Transformer(rcfg.model).eval()
    real.load_state_dict(load_file(weights))
    tok = Tokenizer.from_file("bubblspace-tokenizer/tokenizer.json")
    ids = torch.tensor([tok.encode(LAB12_TEXT).ids])
    real_vocab = 49164 if rcfg.model.vocab_size == 49280 else rcfg.model.vocab_size   # drop the padding rows
    h = final_h(real, ids)[:-1]                                # position t predicts token t + 1
    targets = ids[0, 1:]
    gains = (1 + real.final_norm.w.detach()).double()
    E = real.embed.weight.detach().double()[:real_vocab]
    print(f"        {ids.shape[1]} tokens of text, {len(h)} predictions, {real_vocab} real tokens in the vocabulary")
    res["real"] = h_report("published model, real text", h, gains, E, targets)
    logits = h @ E.T
    ce = F.cross_entropy(logits, targets).item()
    print(f"    cross-entropy on this text {ce:.3f} (perplexity {math.exp(ce):.1f})")
    res["real"]["ce"] = ce
    RESULTS["lab12"] = res


LABS = {1: lab1, 2: lab2, 3: lab3, 4: lab4, 5: lab5, 6: lab6, 7: lab7, 8: lab8, 9: lab9, 10: lab10, 11: lab11, 12: lab12}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    which = [int(a) for a in args] or sorted(LABS)
    for n in which:
        try:
            LABS[n]()
        except ImportError as e:
            print(f"\nLAB {n} skipped: {e}  (run from the BubblSpace repo root with PYTHONPATH=.)")
    if "--json" in sys.argv:
        json.dump(RESULTS, open("lab_results.json", "w"), default=float)
