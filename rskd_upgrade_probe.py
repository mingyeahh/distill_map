# ===========================================================================
# rskd_upgrade_probe.py — zero-training probe for two RSKD-native upgrades
# ===========================================================================
# Upgrade I  (MULTISET CODING): an i.i.d. sample's ORDER carries no
#   information, but RSKD-as-priced pays for it. The multiset costs
#   log2(N!/prod_y k_y!) bits less than the ordered list (enumerative /
#   arithmetic coding over counts — receiver-realizable). This probe
#   measures the savings on real teacher distributions and converts them
#   into "effective N at fixed bytes".
# Upgrade II (BROAD-PROPOSAL CACHE): sample ids from p^(1/T_prop) (the
#   broadest target you will ever train at) and tag each id with a b-bit
#   quantized log p(y). The receiver reconstructs targets for ANY
#   T <= T_prop with self-normalized weights w ~ p^(1/T - 1/T_prop) —
#   bounded in the narrowing direction (the unbounded p_T/p_1 blowup we
#   measured is the widening direction). This probe computes closed-form
#   ESS/M for a T-grid and the tag-bit cost/precision tradeoff.
#
# Paste into ipython (or run) — ~2-3 min. Writes ./probe_plots.png + prints.
# ===========================================================================
import os, time, json, math

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CFG = dict(
    teacher="Qwen/Qwen3-4B-Base",
    coder="Qwen/Qwen3-0.6B-Base",
    seq_len=512, probe_tokens=200_000, bs=8,
    n_list=(4, 8, 16, 32, 64),
    budgets=(4.0, 8.0, 16.0),
    t_props=(1.25, 1.5, 2.0), t_targets=(1.0, 1.25, 1.5, 2.0),
    tag_bits=(4, 6, 8), tag_range_nats=20.0,
    draws_per_pos=4,          # multiset realizations per position
    seed=0, plot_path="./probe_plots.png",
)
if os.environ.get("DM_SMOKE"):
    CFG.update(teacher="Qwen/Qwen3-0.6B-Base", coder="Qwen/Qwen3-0.6B-Base",
               probe_tokens=32_768, bs=2)
for _k in list(CFG):
    _v = os.environ.get("DM_" + _k.upper())
    if _v is not None:
        try:
            CFG[_k] = json.loads(_v)
        except (json.JSONDecodeError, ValueError):
            CFG[_k] = _v

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(CFG["seed"])
_T0 = time.time()
log = lambda m: print(f"[{time.time()-_T0:6.1f}s] {m}", flush=True)

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained(CFG["teacher"])
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
ids, buf = [], []
for row in ds["text"]:
    buf.append(row)
    if sum(len(s) for s in buf) > 2_000_000:
        ids.extend(tok("".join(buf))["input_ids"])
        buf = []
        if len(ids) >= CFG["probe_tokens"]:
            break
L = CFG["seq_len"]
seqs = torch.tensor(np.array(ids[: (CFG["probe_tokens"] // L) * L])).view(-1, L)


def load_lm(repo):
    dt = torch.bfloat16 if DEV == "cuda" else torch.float32
    try:
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=dt)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt)
    return m.to(DEV).eval().requires_grad_(False)


teacher = load_lm(CFG["teacher"])
VOCAB = min(len(tok), teacher.config.vocab_size)
coder = teacher if CFG["coder"] == CFG["teacher"] else load_lm(CFG["coder"])
log(f"models loaded; probing {seqs.shape[0]}x{L} tokens")

LGF = torch.lgamma  # log Gamma for log(n!) = lgamma(n+1)
NMAX = max(CFG["n_list"])
acc = {n: dict(ordered=0.0, saved=0.0, cnt=0) for n in CFG["n_list"]}
ess = {(tp, t): [] for tp in CFG["t_props"] for t in CFG["t_targets"]}
lp_all = []
kl_all = []
LN2 = math.log(2.0)

with torch.no_grad():
    for i in range(0, seqs.shape[0], CFG["bs"]):
        b = seqs[i:i + CFG["bs"]].to(DEV)
        p = F.softmax(teacher(b, use_cache=False).logits[:, :-1, :VOCAB]
                      .float(), dim=-1).reshape(-1, VOCAB)
        bits = (-F.log_softmax(coder(b, use_cache=False)
                               .logits[:, :-1, :VOCAB].float(), dim=-1)
                / LN2).reshape(-1, VOCAB) if coder is not teacher else \
            (-p.clamp_min(1e-30).log2())
        R = p.shape[0]
        # ---- Upgrade III: per-position KL(p || q_coder) in bits -----------
        kl_all.append(((p * bits).sum(1)
                       - (p * (-p.clamp_min(1e-30).log2())).sum(1)).cpu())
        # ---- Upgrade I: ordered vs multiset bits, several realizations ----
        for _ in range(CFG["draws_per_pos"]):
            y = torch.multinomial(p, NMAX, replacement=True)     # [R, NMAX]
            bs_ = bits.gather(1, y)                              # [R, NMAX]
            for n in CFG["n_list"]:
                ordered = bs_[:, :n].sum(1)
                ys = y[:, :n].sort(1).values
                new = torch.ones_like(ys, dtype=torch.bool)
                new[:, 1:] = ys[:, 1:] != ys[:, :-1]
                # run lengths of duplicates -> sum log2(k!) per position
                runpos = torch.arange(n, device=DEV).expand_as(ys)
                start = torch.where(new, runpos, torch.zeros_like(runpos))
                start = torch.cummax(start, dim=1).values
                k = runpos - start + 1.0                # running count in run
                # sum over y of log2(k_y!) = sum over elements of log2(k_run)
                sum_log_kfact = (k.log2()).sum(1)
                saved = (LGF(torch.tensor(float(n + 1), device=DEV))
                         / LN2 - sum_log_kfact).clamp_min(0)
                acc[n]["ordered"] += float(ordered.sum())
                acc[n]["saved"] += float(saved.sum())
                acc[n]["cnt"] += R
        # ---- Upgrade II: broad-proposal ESS, closed form ------------------
        for tp in CFG["t_props"]:
            s = p.clamp_min(1e-30).pow(1.0 / tp)
            s = s / s.sum(1, keepdim=True)
            for t in CFG["t_targets"]:
                if t > tp:
                    continue          # widening direction: not supported
                pt = p.clamp_min(1e-30).pow(1.0 / t)
                pt = pt / pt.sum(1, keepdim=True)
                w = pt / s.clamp_min(1e-38)
                e1 = (s * w).sum(1)                 # = 1
                e2 = (s * w * w).sum(1)
                ess[(tp, t)].append((e1 * e1 / e2.clamp_min(1e-38)).cpu())
            if tp == max(CFG["t_props"]):
                # tag-range check at ids actually sampled from the widest s
                ys2 = torch.multinomial(s, 8, replacement=True)
                lp_all.append(p.clamp_min(1e-30).log()
                              .gather(1, ys2).reshape(-1).cpu())
        if i % (CFG["bs"] * 20) == 0:
            log(f"probe {i}/{seqs.shape[0]} seqs")

print("\n" + "=" * 74)
print("UPGRADE I — multiset coding (order carries no information)")
print("=" * 74)
rows = []
for n in CFG["n_list"]:
    o = acc[n]["ordered"] / acc[n]["cnt"]
    sv = acc[n]["saved"] / acc[n]["cnt"]
    rows.append((n, o / 8, (o - sv) / 8, 100 * sv / o))
    print(f"  N={n:3d}: ordered {o/8:6.2f} B/tok -> multiset {(o-sv)/8:6.2f} "
          f"B/tok  (saves {100*sv/o:4.1f}%)")
for B in CFG["budgets"]:
    n_ord = max((n for n, o, m, _ in rows if o <= B), default=None)
    n_ms = max((n for n, o, m, _ in rows if m <= B), default=None)
    print(f"  at B={B:g} B/tok: ordered coding affords N<={n_ord}, "
          f"multiset affords N<={n_ms}")

print("\n" + "=" * 74)
print("UPGRADE II — broad-proposal cache: sample once at T_prop, tag ids "
      "with\nquantized log p, reweight DOWN to any T <= T_prop (bounded "
      "weights).\nESS/M median [p10] per (proposal, target):")
print("=" * 74)
hdr = "  T_prop \\ T_tgt " + "".join(f"{t:>16g}" for t in CFG["t_targets"])
print(hdr)
for tp in CFG["t_props"]:
    cells = []
    for t in CFG["t_targets"]:
        if t > tp or not ess[(tp, t)]:
            cells.append(f"{'-':>16}")
        else:
            e = torch.cat(ess[(tp, t)]).numpy()
            cells.append(f"{np.median(e):7.3f}[{np.percentile(e, 10):5.3f}]")
    print(f"  T_prop={tp:<6g}  " + "".join(f"{c:>16}" for c in cells))
lp = torch.cat(lp_all).numpy()
print(f"  tag range (log p at ids sampled from widest proposal): "
      f"p1={np.percentile(lp, 1):.1f}, p50={np.percentile(lp, 50):.1f}, "
      f"max={lp.max():.2f} nats (assumed {CFG['tag_range_nats']:g})")
tpm = max(CFG["t_props"])
for b in CFG["tag_bits"]:
    step = CFG["tag_range_nats"] / (2 ** b)
    err = math.exp(step / 2 * abs(1.0 - 1.0 / tpm)) - 1
    print(f"  {b}-bit tag: +{b/8:.2f} B/id, worst-case weight error "
          f"{100*err:.1f}% at T=1 from T_prop={tpm:g} (smaller elsewhere)")
print("=" * 74)

print("\n" + "=" * 74)
print("UPGRADE III — channel-simulation pricing: a cached sample needs only")
print("~KL(p||q_coder) bits (+log overhead), not the cross-entropy paid now")
print("=" * 74)
kl = torch.cat(kl_all).numpy()
print(f"  KL(p||q_c): mean {kl.mean():.2f} b  median {np.median(kl):.2f} b  "
      f"p90 {np.percentile(kl, 90):.2f} b  p99 {np.percentile(kl, 99):.2f} b")
kn = kl * LN2  # nats; practical overhead model: bits ~ KL + log2(KL_nats+1)+2
cs_bits = np.clip(kl + np.log2(kn + 1.0) + 2.0, 0, None)
print(f"  implied bits/id with overhead (KL + log2(KL+1) + 2): "
      f"mean {cs_bits.mean():.2f} b  — compare cross-entropy pricing "
      f"{kl.mean():.2f} + H(p) b and the measured multiset ~2.2 b/id")
for thr in (4.0, 8.0):
    print(f"  positions with KL > {thr:g} b (fallback-flag candidates): "
          f"{100.0 * float((kl > thr).mean()):.1f}%")
print("=" * 74)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ns = [r[0] for r in rows]
axes[0].plot(ns, [r[1] for r in rows], "o-", color="#2a78d6",
             label="ordered (current pricing)")
axes[0].plot(ns, [r[2] for r in rows], "s-", color="#1baf7a",
             label="multiset (upgrade I)")
axes[0].set_xscale("log"); axes[0].set_xlabel("N samples/position")
axes[0].set_ylabel("bytes/token (coder-priced)")
axes[0].set_title("Upgrade I: multiset coding — same information, fewer bytes")
axes[0].legend(); axes[0].grid(alpha=0.4)
_bins = np.linspace(0.0, 1.02, 52)
for tp in CFG["t_props"]:
    for t in CFG["t_targets"]:
        if t >= tp or not ess[(tp, t)]:
            continue
        e = torch.cat(ess[(tp, t)]).numpy()
        axes[1].hist(np.clip(e, 0, 1.01), bins=_bins, histtype="step",
                     lw=1.6, label=f"T_prop={tp:g} -> T={t:g} "
                     f"(med {np.median(e):.2f})")
axes[1].set_xlabel("ESS / M per position")
axes[1].set_ylabel("positions")
axes[1].set_title("Upgrade II: universality tax — ESS of reweighting down")
axes[1].legend(loc="upper left")
fig.tight_layout()
fig.savefig(CFG["plot_path"], dpi=115)
log(f"DONE — {CFG['plot_path']}")
