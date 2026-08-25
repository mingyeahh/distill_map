# ===========================================================================
# qwen_cache_train.py — Exp-3 seed: cache-and-train probe, T=1, head-to-head
# ===========================================================================
# The microbenchmark (cv_microbench.py) passed its gates on two families and
# licensed T=1 cells against the DIRECT incumbent (RSKD, same estimand, same
# cache discipline; rho=0 recovers it exactly). This probe tests the one thing
# closed forms cannot: whether gradient-MSE advantages survive TRAINING —
# including the epoch-reuse regime (stress cell iii), where a fixed cache
# freezes the sampling noise and the student can memorize it.
#
# Design (all pre-registered):
#   teacher  Qwen/Qwen3-4B-Base   -> cached once over `cache_tokens` tokens
#   coder    Qwen/Qwen3-0.6B-Base -> the transmitted small LM; every stored ID
#            is priced/entropy-coded at -log2 q_coder(y|ctx) (realizable)
#   student  small Qwen3 config, trained FROM SCRATCH; identical init and
#            batch order for every arm (paired comparison, one seed is fair)
#   arms at matched measured bytes/token, budgets B in {16, 32}:
#     rskd{B}      N_B ids ~ p                      (direct incumbent)
#     hyb{B}       top-k head (floor-quantized, r>=0) + M_B ids ~ r/|r|_1
#                  + dithered 8-bit ||r||_1 scalar  (the method)
#     tkr{B}       renormalized top-k target        (deterministic, biased)
#     rskd{Bmin}F  fresh ids re-drawn EACH epoch    (diagnostic: isolates the
#                  reuse penalty; same per-epoch bytes, 3x total storage)
#     top64        renormalized top-64              (generous-budget ceiling)
#     ce           cross-entropy only               (floor)
#   3 epochs over the SAME fixed cache; loss = alpha*CE + (1-alpha)*KD.
# Predictions: hyb tracks rskd early and pulls ahead across epochs 2-3 (rskd's
# frozen-noise memorization shows as its cache-KD-loss dropping below true KL
# — the "memo gap" panel); tkr leads briefly then plateaus at its bias floor;
# rskd-fresh recovers most of rskd's late deficit vs hyb if reuse is the cause.
#
# Usage: paste into ipython on the GPU box (%paste or %run -i). Writes
# ./train_plots.png (refreshed at least once a minute) and ./train_results.json.
# Runtime: ~30-40 min on one H200 (cache ~6 min + 9 arms x ~2.5-3.5 min);
# ~50-70 min on an A100 (same settings fit its 80 GB). Knobs:
# DM_CACHE_TOKENS=4000000 or DM_EPOCHS=2 to shorten; any CFG key via
# DM_<KEY>. DM_SMOKE=1 runs a tiny local config.
# ===========================================================================
import os, time, json, math, traceback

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
    seq_len=512,
    cache_tokens=16_000_000,
    calib_tokens=200_000,
    # --- CURRENT EXPERIMENT: SCALE-UP (T=1). Budgets up to 16 B/tok,
    # 12 epochs = 192M visits/arm (1.5x the confirmed floor run).
    # Questions: does the full-stack gain (-3.1% PPL at B=8, 8 epochs)
    # keep growing with horizon; does it hold at B=16 (rskdS16 affords
    # N~56 vs rskd16's N=31); does the bytes curve (4/8/16) steepen.
    # Only trust |delta| > ~1% PPL at single-seed scale.
    budgets=(4.0, 8.0, 16.0),
    head_k_candidates=(1, 2, 4),
    hyb_variants=(),
    arms=("rskd4", "rskd8", "rskd16", "rskdS8", "rskdS16", "ce"),
    fresh_budget=8.0,       # budget of the fresh-redraw arm (None = min)
    # earlier presets:
    #   variant test:  budgets=(16.0,), head_k_candidates=(2,4,8,16),
    #                  hyb_variants=("D","M","C"), arms=("rskd16","hyb16",
    #                  "hybD16","hybM16","hybC16"), alpha=0.5
    #   full grid:     budgets=(16.0, 32.0), hyb_variants=(), arms=None,
    #                  alpha=0.5
    prob_bits=10, prob_log2_step=1.0 / 48, scalar_bits=8,
    epochs=12,
    alpha=0.1,
    defensive_eps=0.1,      # hybM proposal: (1-eps)*|r|/l1 + eps*p
    # student (from scratch)
    s_hidden=512, s_layers=8, s_heads=8, s_kv_heads=4, s_head_dim=64,
    s_intermediate=1536,
    lr=1e-3, warmup_steps=100, weight_decay=0.1, grad_clip=1.0,
    micro_bs=32, grad_accum=1,     # same 16k tokens/step as 16x2 on A100
    eval_every=150,
    val_tokens=120_000, kl_pos=4096, memo_pos=4096,
    logit_chunk=2048,
    cache_bs=16,
    seed=0,
    plot_path="./train_plots.png",
    json_path="./train_results.json",
    plot_every_s=60,
)
if os.environ.get("DM_SMOKE"):
    CFG.update(teacher="Qwen/Qwen3-0.6B-Base", coder="Qwen/Qwen3-0.6B-Base",
               cache_tokens=98_304, calib_tokens=32_768, budgets=(16.0,),
               epochs=2, s_hidden=256, s_layers=4, s_heads=4, s_kv_heads=2,
               s_head_dim=64, s_intermediate=768, micro_bs=2, grad_accum=2,
               eval_every=20, val_tokens=16_384, kl_pos=256, memo_pos=256,
               cache_bs=2, plot_every_s=20)
for _k in list(CFG):   # per-key env overrides, e.g. DM_CACHE_TOKENS=3000000
    _v = os.environ.get("DM_" + _k.upper())
    if _v is not None:
        try:
            CFG[_k] = json.loads(_v)
        except (json.JSONDecodeError, ValueError):
            CFG[_k] = _v

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(CFG["seed"])
RNG = np.random.default_rng(CFG["seed"])
L = CFG["seq_len"]
LS = CFG["prob_log2_step"]
DELTA = 2.0 / 2 ** CFG["scalar_bits"]
LN2 = math.log(2.0)

RES = dict(history={}, cal={}, ledger={})
_T0 = time.time()
_LAST_PLOT = [0.0]


def log(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ plotting
C = dict(rskd="#2a78d6", hyb="#eb6834", tkr="#e87ba4", top64="#1baf7a",
         ce="#898781", fresh="#4a3aa7", ink="#0b0b0b", ink2="#52514e",
         muted="#898781", grid="#e1e0d9", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
    "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"],
    "xtick.color": C["muted"], "ytick.color": C["muted"],
    "text.color": C["ink"], "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "legend.fontsize": 7.5, "axes.titlesize": 10,
    "lines.linewidth": 1.8,
})


def arm_style(name):
    base = name.rstrip("F").rstrip("0123456789")
    col = dict(rskd=C["rskd"], rskdM="#008300", rskdS="#4a3aa7",
               hyb=C["hyb"],
               hybD="#eda100", hybM="#00a3a3", hybC="#e34948",
               tkr=C["tkr"], top=C["top64"],
               ce=C["ce"]).get(base, C["ink2"])
    if name.endswith("F"):
        col = C["fresh"]
    ls = "--" if (any(ch.isdigit() for ch in name)
                  and name.rstrip("F").endswith("16")) else "-"
    return col, ls


def _epoch_lines(ax):
    tok_ep = RES.get("tokens_per_epoch")
    if tok_ep:
        for e in range(1, CFG["epochs"]):
            ax.axvline(e * tok_ep / 1e6, color=C["grid"], lw=1.0)


def _panel_nll(ax):
    for name, h in RES["history"].items():
        col, ls = arm_style(name)
        ax.plot(np.array(h["tokens"]) / 1e6, np.exp(np.array(h["val_nll"])),
                ls, color=col, label=name)
    _epoch_lines(ax)
    ax.set_yscale("log")
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("held-out perplexity")
    ax.set_title("1. Validation perplexity (epoch boundaries marked)")
    ax.legend(ncol=2, loc="upper right")


def _panel_kl(ax):
    for name, h in RES["history"].items():
        if name == "ce" or not h.get("kl"):
            continue
        col, ls = arm_style(name)
        ax.plot(np.array(h["tokens"]) / 1e6, np.exp(np.array(h["kl"])),
                ls, color=col, label=name)
    _epoch_lines(ax)
    ax.set_yscale("log")
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("student/teacher perplexity ratio (1 = perfect)")
    ax.set_title("2. Teacher match on held-out positions")
    ax.legend(ncol=2, loc="upper right")


def _panel_delta(ax):
    hist = RES["history"]
    for B in CFG["budgets"]:
        ref = hist.get(f"rskd{B:g}")
        if not ref:
            continue
        for pre in ("rskdM", "rskdS", "hyb", "hybD", "hybM", "hybC", "tkr"):
            a = hist.get(f"{pre}{B:g}")
            if a:
                n = min(len(a["val_nll"]), len(ref["val_nll"]))
                col, ls = arm_style(f"{pre}{B:g}")
                ax.plot(np.array(a["tokens"][:n]) / 1e6,
                        100 * (np.exp(np.array(a["val_nll"][:n])
                                      - np.array(ref["val_nll"][:n])) - 1),
                        ls, color=col, label=f"{pre}{B:g} vs rskd{B:g}")
    ax.axhline(0, color=C["ink"], lw=0.8)
    _epoch_lines(ax)
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("perplexity delta vs matched-byte RSKD (%)")
    ax.set_title("3. Head-to-head vs RSKD (below 0 = wins)")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="lower left")


def _panel_memo(ax):
    for name, h in RES["history"].items():
        if name == "ce" or not h.get("memo"):
            continue
        col, ls = arm_style(name)
        _m = np.array([np.nan if v is None else v for v in h["memo"]],
                      dtype=float)
        ax.plot(np.array(h["tokens"]) / 1e6, 100 * (np.exp(_m) - 1), ls,
                color=col, label=name)
    ax.axhline(0, color=C["ink"], lw=0.8)
    _epoch_lines(ax)
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("cache KD loss vs dense KD loss (%)")
    ax.set_title("4. Noise memorization: gap driven below 0 = student\n"
                 "fitting its arm's frozen samples (stress cell iii)")
    ax.legend(ncol=2, loc="lower left")


def _panel_final(ax):
    names, vals = [], []
    for name, h in RES["history"].items():
        if h["val_nll"]:
            names.append(name)
            vals.append(math.exp(h["val_nll"][-1]))
    xs = np.arange(len(names))
    for i, (n, v) in enumerate(zip(names, vals)):
        col, _ = arm_style(n)
        ax.bar(i, v, 0.65, color=col)
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5,
                color=C["ink2"], rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    if vals:
        ax.set_ylim(min(vals) * 0.985, max(vals) * 1.01)
    ax.set_ylabel("final held-out perplexity")
    ax.set_title("5. Final perplexity at matched measured bytes")


def _panel_ledger(ax):
    d = RES["ledger"]
    names = list(d.keys())
    for i, n in enumerate(names):
        col, _ = arm_style(n)
        ax.bar(i, d[n], 0.65, color=col)
        ax.text(i, d[n], f"{d[n]:.1f}", ha="center", va="bottom", fontsize=7,
                color=C["ink2"])
    for B in CFG["budgets"]:
        ax.axhline(B, color=C["ink"], lw=0.8, ls=":")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("realized bytes/token (measured, coder-priced)")
    ax.set_title("6. Honest ledger: realized storage per arm\n"
                 + RES.get("cal_note", ""))


PANELS = [_panel_nll, _panel_kl, _panel_delta, _panel_memo, _panel_final,
          _panel_ledger]


def save_plots(force=False):
    if not force and time.time() - _LAST_PLOT[0] < CFG["plot_every_s"]:
        return
    _LAST_PLOT[0] = time.time()
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    for ax, panel in zip(axes.ravel(), PANELS):
        try:
            panel(ax)
        except Exception:
            ax.text(0.5, 0.5, "pending...", ha="center", va="center",
                    color=C["muted"], fontsize=12, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(
        f"Cache-and-train probe (T=1, head-to-head vs RSKD) — teacher "
        f"{CFG['teacher']}, coder {CFG['coder']}, from-scratch student "
        f"{CFG['s_hidden']}x{CFG['s_layers']}, {CFG['epochs']} epochs over a "
        f"{CFG['cache_tokens']/1e6:.1f}M-token cache, alpha={CFG['alpha']}  "
        f"[{time.time() - _T0:.0f}s]", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(CFG["plot_path"], dpi=110)
    plt.close(fig)
    log(f"plots -> {CFG['plot_path']}")


# =========================================================== stage 1: data
log(f"device={DEV}  teacher={CFG['teacher']}  coder={CFG['coder']}")
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config

tok = AutoTokenizer.from_pretrained(CFG["teacher"])


def stream_tokens(split, want_tokens):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split=split)
    ids, buf = [], []
    for row in ds["text"]:
        buf.append(row)
        if sum(len(s) for s in buf) > 2_000_000:
            ids.extend(tok("".join(buf), return_attention_mask=False)
                       ["input_ids"])
            buf = []
            if len(ids) >= want_tokens:
                break
    if len(ids) < want_tokens and buf:
        ids.extend(tok("".join(buf), return_attention_mask=False)["input_ids"])
    if len(ids) < want_tokens:
        log(f"warning: {split} split has only {len(ids)} tokens "
            f"(wanted {want_tokens}); using what's there")
    return ids[:want_tokens]


need = CFG["calib_tokens"] + CFG["cache_tokens"] + L
train_ids = stream_tokens("train", need)
val_ids = stream_tokens("validation", CFG["val_tokens"] + L)
calib_seqs = torch.tensor(
    np.array(train_ids[:CFG["calib_tokens"]])
    [: (CFG["calib_tokens"] // L) * L]).view(-1, L)
cache_stream = train_ids[CFG["calib_tokens"]:]
n_seq = min(CFG["cache_tokens"], len(cache_stream)) // L
cache_seqs = torch.tensor(np.array(cache_stream[: n_seq * L])).view(n_seq, L)
val_seqs = torch.tensor(
    np.array(val_ids[: (CFG["val_tokens"] // L) * L])).view(-1, L)
log(f"data: calib {tuple(calib_seqs.shape)}, cache {tuple(cache_seqs.shape)}, "
    f"val {tuple(val_seqs.shape)}")


def load_lm(repo, dt):
    try:
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=dt)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt)
    return m.to(DEV).eval().requires_grad_(False)


teacher = load_lm(CFG["teacher"], torch.bfloat16 if DEV == "cuda"
                  else torch.float32)
VOCAB_FULL = teacher.config.vocab_size
VOCAB = min(len(tok), VOCAB_FULL)
coder = (teacher if CFG["coder"] == CFG["teacher"] else
         load_lm(CFG["coder"], torch.bfloat16 if DEV == "cuda"
                 else torch.float32))
log(f"teacher+coder loaded; using {VOCAB}/{VOCAB_FULL} logit rows")


@torch.no_grad()
def tc_rows(seq_batch):
    """teacher probs p (fp32) and coder bits -log2 qc (fp32) for every
    predicting position (t in [0, L-1)) of a [b, L] batch, flattened."""
    b = seq_batch.to(DEV)
    tl = teacher(b, use_cache=False).logits[:, :-1, :VOCAB]
    p = F.softmax(tl.float(), dim=-1).reshape(-1, VOCAB)
    cl = coder(b, use_cache=False).logits[:, :-1, :VOCAB]
    bits = (-F.log_softmax(cl.float(), dim=-1) / LN2).reshape(-1, VOCAB)
    nxt = b[:, 1:].reshape(-1)
    return p, bits, nxt


# ==================================== stage 2: calibration -> arm parameters
def head_quant(vals):
    c = torch.ceil(-vals.clamp_min(1e-30).log2() / LS)
    c = c.clamp(0, 2 ** CFG["prob_bits"] - 1)
    return c.to(torch.int16)


def head_decode(codes, vals=None):
    vh = torch.exp2(-codes.float() * LS)
    return torch.minimum(vh, vals) if vals is not None else vh


def head_quant_dither(vals):
    """Two-point randomized rounding in PROBABILITY space: the decoded head
    value is exactly unbiased, E[decode(c)] = v (up to the clamp), so the
    head's floor-pattern micro-bias is randomized away (hybD variant)."""
    x = -vals.clamp_min(1e-30).log2() / LS
    c0 = torch.floor(x)
    d0 = torch.exp2(-c0 * LS)            # >= v
    d1 = torch.exp2(-(c0 + 1) * LS)      # <  v
    theta = ((vals - d1) / (d0 - d1).clamp_min(1e-12)).clamp(0, 1)
    c = c0 + (torch.rand_like(vals) >= theta).float()
    return c.clamp(0, 2 ** CFG["prob_bits"] - 1).to(torch.int16)


_v = torch.rand(256) * 0.3 + 1e-4
_dm = torch.stack([head_decode(head_quant_dither(_v[None, :]))[0]
                   for _ in range(4000)]).mean(0)
assert float((_dm - _v).abs().max()) < 1e-3, "dithered head quantizer biased"
log(f"dithered-head self-test passed (max |E[decode]-v| = "
    f"{float((_dm - _v).abs().max()):.2e})")
del _v, _dm


def multiset_saved_bits(y):
    """log2(n!/prod_y k_y!) per row: the bits an order-invariant
    (enumerative/arithmetic) coder saves on an i.i.d. id list [R, n]."""
    n = y.shape[1]
    if n <= 1:
        return torch.zeros(y.shape[0], device=y.device)
    ys = y.sort(1).values
    new = torch.ones_like(ys, dtype=torch.bool)
    new[:, 1:] = ys[:, 1:] != ys[:, :-1]
    runpos = torch.arange(n, device=y.device).expand_as(ys)
    start = torch.where(new, runpos, torch.zeros_like(runpos))
    start = torch.cummax(start, 1).values
    k = (runpos - start + 1).float()
    return (math.lgamma(n + 1) / LN2 - k.log2().sum(1)).clamp_min(0)


def systematic_sample(p, n):
    """Stratified-CDF draw: one shared uniform per row, n equispaced probes.
    E[count_y] = n*p_y exactly (unbiased empirical measure, uniform 1/n
    weights) with near-deterministic head counts. Output ids are sorted, so
    the payload IS the sorted multiset."""
    cdf = p.cumsum(1)
    grid = (torch.rand(p.shape[0], 1, device=p.device)
            + torch.arange(n, device=p.device)[None, :]) / n
    ids = torch.searchsorted(cdf, grid.contiguous(), right=True)
    return ids.clamp_max(p.shape[1] - 1)


t0 = time.time()
acc = dict(bits_p=0.0, n=0)
kacc = {k: dict(head_bits=0.0, l1=0.0, l2=0.0, bits_s=0.0)
        for k in CFG["head_k_candidates"]}
_KMAX = max(CFG["head_k_candidates"])
_NCODE = 2 ** CFG["prob_bits"]
_tab_sum = torch.zeros(_KMAX * _NCODE, dtype=torch.float64, device=DEV)
_tab_cnt = torch.zeros(_KMAX * _NCODE, dtype=torch.float64, device=DEV)
MS_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64)
ms_acc = {n: [0.0, 0.0, 0] for n in MS_GRID}   # ordered bits, saved bits, cnt
ms_acc_sys = {n: [0.0, 0.0, 0] for n in MS_GRID}
for i in range(0, calib_seqs.shape[0], CFG["cache_bs"]):
    p, bits, _ = tc_rows(calib_seqs[i:i + CFG["cache_bs"]])
    R = p.shape[0]
    acc["bits_p"] += float((p * bits).sum())
    acc["n"] += R
    vals, idx = p.topk(max(CFG["head_k_candidates"]), dim=1)
    _codes = head_quant(vals)
    vh_all = head_decode(_codes)             # receiver-exact decode
    # calibrated centered decode (hybC): per-(rank, code) mean of true v
    _flat = (torch.arange(_KMAX, device=DEV)[None, :] * _NCODE
             + _codes.long()).reshape(-1)
    _tab_sum += torch.bincount(_flat, weights=vals.reshape(-1).double(),
                               minlength=_KMAX * _NCODE)
    _tab_cnt += torch.bincount(_flat, minlength=_KMAX * _NCODE)
    ym = torch.multinomial(p, max(MS_GRID), replacement=True)
    bm = bits.gather(1, ym)
    for n in MS_GRID:
        ms_acc[n][0] += float(bm[:, :n].sum())
        ms_acc[n][1] += float(multiset_saved_bits(ym[:, :n]).sum())
        ms_acc[n][2] += R
    for n in MS_GRID:
        ysn = systematic_sample(p, n)
        ms_acc_sys[n][0] += float(bits.gather(1, ysn).sum())
        ms_acc_sys[n][1] += float(multiset_saved_bits(ysn).sum())
        ms_acc_sys[n][2] += R
    for k in CFG["head_k_candidates"]:
        r = p.clone()
        r.scatter_add_(1, idx[:, :k], -vh_all[:, :k])
        r.clamp_min_(0)
        l1 = r.sum(1)
        kacc[k]["l1"] += float(l1.sum())
        kacc[k]["l2"] += float((r * r).sum())
        kacc[k]["head_bits"] += float(bits.gather(1, idx[:, :k]).sum())
        kacc[k]["bits_s"] += float(
            ((r / l1.clamp_min(1e-12)[:, None]) * bits).sum())
    del p, bits
# CODE_CENTER[rank, code] = E[v | rank, code] on calibration (geometric
# cell midpoint where a (rank, code) cell was never observed); transmitted
# once, ~2 KB -> ~0.0003 B/tok amortized: the deterministic head decodes
# bias-free ACROSS the corpus by construction (the "correction in the
# expected place" variant)
_mid = torch.exp2(-(torch.arange(_NCODE, device=DEV).float() - 0.5)
                  * LS).clamp(max=1.0)
CODE_CENTER = torch.where(
    _tab_cnt > 0, _tab_sum / _tab_cnt.clamp_min(1),
    _mid.repeat(_KMAX).double()).float().view(_KMAX, _NCODE)
del _tab_sum, _tab_cnt, _mid

bits_p = acc["bits_p"] / acc["n"]
CAL = dict(bits_p=bits_p)
for k, a in kacc.items():
    CAL[k] = dict(head_bytes=(k * CFG["prob_bits"] + a["head_bits"] / acc["n"])
                  / 8.0, l1=a["l1"] / acc["n"],
                  l2=a["l2"] / acc["n"], bits_s=a["bits_s"] / acc["n"])
MS_BYTES = {n: (ms_acc[n][0] - ms_acc[n][1]) / ms_acc[n][2] / 8.0
            for n in MS_GRID}
MS_BYTES_SYS = {n: (ms_acc_sys[n][0] - ms_acc_sys[n][1]) / ms_acc_sys[n][2]
                / 8.0 for n in MS_GRID}
ARMP = {}   # per budget: N, codec k, M, tkrenorm k
for B in CFG["budgets"]:
    N = max(1, round(B * 8.0 / bits_p))
    best = None
    for k in CFG["head_k_candidates"]:
        c = CAL[k]
        M = (B - c["head_bytes"] - CFG["scalar_bits"] / 8) * 8.0 / c["bits_s"]
        if M >= 1.0:
            mse = (c["l1"] ** 2 - c["l2"]) / M
            if best is None or mse < best[0]:
                best = (mse, k, int(M))
    if best is None:
        raise RuntimeError(f"budget B={B} cannot fit any codec head + samples;"
                           " lower head_k_candidates or raise the budget")
    tk = max((k for k in CFG["head_k_candidates"]
              if CAL[k]["head_bytes"] <= B), default=min(CFG["head_k_candidates"]))
    ARMP[B] = dict(N=N, k=best[1], M=best[2], tkr_k=tk)
    N_ms = max((n for n in MS_GRID if MS_BYTES[n] <= B),
               default=min(MS_GRID))
    ARMP[B]["N_ms"] = N_ms
    N_sys = max((n for n in MS_GRID if MS_BYTES_SYS[n] <= B),
                default=min(MS_GRID))
    ARMP[B]["N_sys"] = N_sys
    log(f"calib B={B:g}: RSKD N={N} (ids {bits_p:.2f} b) | rskdM N={N_ms} "
        f"(multiset {MS_BYTES[N_ms]:.2f} B/tok) | rskdS N={N_sys} "
        f"(systematic {MS_BYTES_SYS[N_sys]:.2f} B/tok) | hybrid k={ARMP[B]['k']} "
        f"M={ARMP[B]['M']} (resid ids {CAL[ARMP[B]['k']]['bits_s']:.2f} b, "
        f"l1={CAL[ARMP[B]['k']]['l1']:.3f}) | tkrenorm k={tk}")
# variant parameters (always computed; payloads built only if an arm asks)
_kv = ARMP[Bmin_ := min(CFG["budgets"])]["k"]
_cv = CAL[_kv]
VARP = dict(
    D=dict(k=_kv, M=max(1, int((Bmin_ - _cv["head_bytes"]
                                - CFG["scalar_bits"] / 8) * 8.0
                               / (_cv["bits_s"] + 1.0)))),      # +1 sign bit
    M=dict(k=_kv, eps=CFG["defensive_eps"],
           M=max(1, int((Bmin_ - _cv["head_bytes"]) * 8.0
                        / ((1 - CFG["defensive_eps"]) * _cv["bits_s"]
                           + CFG["defensive_eps"] * bits_p + 8.0)))),
    C=dict(k=_kv, M=max(1, int((Bmin_ - _cv["head_bytes"]
                                - CFG["scalar_bits"] / 8) * 8.0
                               / (_cv["bits_s"] + 1.0)))))     # +1 sign bit
log(f"variants @B={Bmin_:g}: hybD k={VARP['D']['k']} M={VARP['D']['M']} "
    f"(sign bits) | hybM k={VARP['M']['k']} M={VARP['M']['M']} "
    f"(8-bit stored weights, eps={VARP['M']['eps']}) | hybC "
    f"k={VARP['C']['k']} M={VARP['C']['M']} (centered decode, sign bits)")

RES["cal"] = dict(bits_p=bits_p, varp=VARP,
                  per_budget={f"{B:g}": ARMP[B] for B in CFG["budgets"]})
RES["cal_note"] = (f"coder-priced IDs: p-samples {bits_p:.1f} b/id; "
                   + " ".join(f"B{B:g}: N={ARMP[B]['N']} M={ARMP[B]['M']}"
                              for B in CFG["budgets"]))
log(f"calibration done ({time.time()-t0:.1f}s)")
save_plots(force=True)

# ============================================= stage 3: build the cache
Bmin = min(CFG["budgets"])
Bmax = max(CFG["budgets"])
FRESH_B = float(CFG.get("fresh_budget") or Bmin)
ARMS_PRE = []
for B in CFG["budgets"]:
    ARMS_PRE += [f"rskd{B:g}", f"hyb{B:g}", f"tkr{B:g}"]
ARMS_PRE += [f"rskd{FRESH_B:g}F", "top64", "ce"]
for v in (CFG["hyb_variants"] or ()):
    ARMS_PRE.append(f"hyb{v}{Bmin:g}")
if CFG.get("arms"):
    ARMS_PRE = list(CFG["arms"])
K_HYB = {B: ARMP[B]["k"] for B in CFG["budgets"]}
K_SET = sorted(set(K_HYB.values()))
N_MAX = ARMP[Bmax]["N"]
N_STORE = max([N_MAX] + [ARMP[B]["N_ms"] for B in CFG["budgets"]
               if any(a == f"rskdM{B:g}" for a in ARMS_PRE)])
SYS_BUDGETS = [B for B in CFG["budgets"]
               if any(a == f"rskdS{B:g}" for a in ARMS_PRE)]
SYS_COLS = {}
_c0_ = 0
for B in SYS_BUDGETS:
    SYS_COLS[B] = (_c0_, _c0_ + ARMP[B]["N_sys"])
    _c0_ += ARMP[B]["N_sys"]
N_SYS_STORE = max(1, _c0_)
N_FRESH = ARMP[FRESH_B]["N"]
M_MAX = max(ARMP[B]["M"] for B in CFG["budgets"])
TOPK_STORE = 64
HEAD_KS = sorted(set(K_HYB.values())
                 | {ARMP[B]["tkr_k"] for B in CFG["budgets"]})
n_fresh_draws = (CFG["epochs"] - 1) if any(
    a.endswith("F") for a in (CFG.get("arms") or ["x F"])) else 0
n_fresh_draws = max(0, n_fresh_draws)
P_ALL = n_seq * (L - 1)

ARMS = list(ARMS_PRE)
BUILD_D = any(a.startswith("hybD") for a in ARMS)
BUILD_M = any(a.startswith("hybM") for a in ARMS)
BUILD_C = any(a.startswith("hybC") for a in ARMS)
log("arms: " + " ".join(ARMS))

# payloads live in DISK-BACKED memmaps so host RAM stays bounded no matter
# how the box is cgroup-limited (a prior run was OOM-killed by host RAM)
STORE_DIR = "./cache_store"
os.makedirs(STORE_DIR, exist_ok=True)


def mmap_new(name, dtype, shape):
    return np.lib.format.open_memmap(os.path.join(STORE_DIR, name + ".npy"),
                                     mode="w+", dtype=dtype, shape=shape)


top_idx_mm = mmap_new("top_idx", np.int32, (P_ALL, TOPK_STORE))
top_code_mm = mmap_new("top_code", np.int16, (P_ALL, TOPK_STORE))
rskd_mm = mmap_new("rskd", np.int32, (P_ALL, N_STORE))
BUILD_S = any(a.startswith("rskdS") for a in ARMS)
if BUILD_S:
    rskdS_mm = mmap_new("rskdS", np.int32, (P_ALL, N_SYS_STORE))
fresh_mm = mmap_new("fresh", np.int32,
                    (P_ALL, max(1, n_fresh_draws * N_FRESH)))
hyb_mm = {k: mmap_new(f"hyb_k{k}", np.int32, (P_ALL, M_MAX)) for k in K_SET}
scal_mm = {k: mmap_new(f"scal_k{k}", np.uint8, (P_ALL,)) for k in K_SET}
if BUILD_D:
    hybD_ids_mm = mmap_new("hybD_ids", np.int32, (P_ALL, VARP["D"]["M"]))
    hybD_sign_mm = mmap_new("hybD_sign", np.int8, (P_ALL, VARP["D"]["M"]))
    hybD_code_mm = mmap_new("hybD_code", np.int16, (P_ALL, VARP["D"]["k"]))
    hybD_scal_mm = mmap_new("hybD_scal", np.uint8, (P_ALL,))
if BUILD_M:
    hybM_ids_mm = mmap_new("hybM_ids", np.int32, (P_ALL, VARP["M"]["M"]))
    hybM_w_mm = mmap_new("hybM_w", np.uint8, (P_ALL, VARP["M"]["M"]))
if BUILD_C:
    hybC_ids_mm = mmap_new("hybC_ids", np.int32, (P_ALL, VARP["C"]["M"]))
    hybC_sign_mm = mmap_new("hybC_sign", np.int8, (P_ALL, VARP["C"]["M"]))
    hybC_scal_mm = mmap_new("hybC_scal", np.uint8, (P_ALL,))
_disk_gb = sum(m.nbytes for m in
               [top_idx_mm, top_code_mm, rskd_mm, fresh_mm]
               + list(hyb_mm.values()) + list(scal_mm.values())) / 1e9
log(f"payload store: {STORE_DIR} ({_disk_gb:.1f} GB on disk)")
led = {}


def led_add(key, v):
    led[key] = led.get(key, 0.0) + v


import resource


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


memo_dense = []
t0 = time.time()
row0 = 0
for i in range(0, n_seq, CFG["cache_bs"]):
    p, bits, _ = tc_rows(cache_seqs[i:i + CFG["cache_bs"]])
    R = p.shape[0]
    vals, idx = p.topk(TOPK_STORE, dim=1)
    codes = head_quant(vals)
    top_idx_mm[row0:row0 + R] = idx.int().cpu().numpy()
    top_code_mm[row0:row0 + R] = codes.cpu().numpy()
    cs = bits.gather(1, idx).cumsum(1)
    led_add("top_head_bits", float(cs[:, -1].sum()))
    for k in HEAD_KS:
        led_add(f"head_bits_k{k}", float(cs[:, k - 1].sum()))
    del cs
    # RSKD ids (arm B uses the first N_B of the shared draw) + fresh re-draws
    ids = torch.multinomial(p, N_STORE + n_fresh_draws * N_FRESH,
                            replacement=True)
    rskd_mm[row0:row0 + R] = ids[:, :N_STORE].int().cpu().numpy()
    if n_fresh_draws > 0:
        fresh_mm[row0:row0 + R] = ids[:, N_STORE:].int().cpu().numpy()
    csr = bits.gather(1, ids[:, :N_STORE]).cumsum(1)
    for B in CFG["budgets"]:
        led_add(f"rskd{B:g}_bits", float(csr[:, ARMP[B]["N"] - 1].sum()))
        if f"rskdM{B:g}" in ARMS:
            nm = ARMP[B]["N_ms"]
            led_add(f"rskdM{B:g}_bits",
                    float(csr[:, nm - 1].sum())
                    - float(multiset_saved_bits(ids[:, :nm]).sum()))
    del csr
    if BUILD_S:
        parts = []
        for B in SYS_BUDGETS:
            ysn = systematic_sample(p, ARMP[B]["N_sys"])
            parts.append(ysn)
            led_add(f"rskdS{B:g}_bits",
                    float(bits.gather(1, ysn).sum())
                    - float(multiset_saved_bits(ysn).sum()))
        rskdS_mm[row0:row0 + R] = torch.cat(parts, 1).int().cpu().numpy()
        del parts
    # hybrid payloads: build once per distinct codec k, ledger per budget
    built = {}
    for k in K_SET:
        r = p.clone()
        r.scatter_add_(1, idx[:, :k], -head_decode(codes[:, :k].to(DEV)))
        r.clamp_min_(0)             # receiver-exact head => r >= 0 up to clamp
        l1 = r.sum(1)
        r.add_(1e-20)
        hy = torch.multinomial(r, M_MAX, replacement=True)
        sc = torch.clamp(torch.floor(l1 / DELTA + torch.rand_like(l1)),
                         0, 255).to(torch.uint8)
        hyb_mm[k][row0:row0 + R] = hy.int().cpu().numpy()
        scal_mm[k][row0:row0 + R] = sc.cpu().numpy()
        built[k] = hy
        del r
    for B in CFG["budgets"]:
        led_add(f"hyb{B:g}_resid_bits",
                float(bits.gather(1, built[K_HYB[B]][:, :ARMP[B]["M"]]).sum()))
    del built
    if BUILD_D:
        kD, MD_ = VARP["D"]["k"], VARP["D"]["M"]
        cD = head_quant_dither(vals[:, :kD])
        hybD_code_mm[row0:row0 + R] = cD.cpu().numpy()
        rD = p.clone()
        rD.scatter_add_(1, idx[:, :kD], -head_decode(cD))
        aD = rD.abs()
        l1D = aD.sum(1)
        aD.add_(1e-20)
        yD = torch.multinomial(aD, MD_, replacement=True)
        hybD_ids_mm[row0:row0 + R] = yD.int().cpu().numpy()
        hybD_sign_mm[row0:row0 + R] = \
            torch.sign(rD.gather(1, yD)).to(torch.int8).cpu().numpy()
        hybD_scal_mm[row0:row0 + R] = torch.clamp(
            torch.floor(l1D / DELTA + torch.rand_like(l1D)),
            0, 255).to(torch.uint8).cpu().numpy()
        led_add("hybD_resid_bits", float(bits.gather(1, yD).sum()))
        del rD, aD, yD, cD
    if BUILD_M:
        kM, MM_, eps = VARP["M"]["k"], VARP["M"]["M"], VARP["M"]["eps"]
        rM = p.clone()
        rM.scatter_add_(1, idx[:, :kM], -head_decode(codes[:, :kM]))
        rM.clamp_min_(0)
        l1M = rM.sum(1).clamp_min(1e-12)
        sig = (1 - eps) * rM / l1M[:, None] + eps * p
        yM = torch.multinomial(sig, MM_, replacement=True)
        w = rM.gather(1, yM) / sig.gather(1, yM).clamp_min(1e-30)
        # w in [0, l1/(1-eps)] <= ~0.5 << 2 = quantizer range; dithered so
        # E[w_hat] = w keeps the estimator exactly unbiased
        hybM_w_mm[row0:row0 + R] = torch.clamp(
            torch.floor(w / DELTA + torch.rand_like(w)),
            0, 255).to(torch.uint8).cpu().numpy()
        hybM_ids_mm[row0:row0 + R] = yM.int().cpu().numpy()
        led_add("hybM_resid_bits", float(bits.gather(1, yM).sum()))
        del rM, sig, yM, w
    if BUILD_C:
        kC, MC_ = VARP["C"]["k"], VARP["C"]["M"]
        vC = CODE_CENTER[torch.arange(kC, device=DEV)[None, :],
                         codes[:, :kC].long()]
        rC = p.clone()
        rC.scatter_add_(1, idx[:, :kC], -vC)
        aC = rC.abs()
        l1C = aC.sum(1)
        aC.add_(1e-20)
        yC = torch.multinomial(aC, MC_, replacement=True)
        hybC_ids_mm[row0:row0 + R] = yC.int().cpu().numpy()
        hybC_sign_mm[row0:row0 + R] = \
            torch.sign(rC.gather(1, yC)).to(torch.int8).cpu().numpy()
        hybC_scal_mm[row0:row0 + R] = torch.clamp(
            torch.floor(l1C / DELTA + torch.rand_like(l1C)),
            0, 255).to(torch.uint8).cpu().numpy()
        led_add("hybC_resid_bits", float(bits.gather(1, yC).sum()))
        del rC, aC, yC, vC
    memo_left = CFG["memo_pos"] - sum(m.shape[0] for m in memo_dense)
    if memo_left > 0:
        memo_dense.append(p[:memo_left].to(torch.bfloat16).cpu())
    del p, bits
    row0 += R
    if i % (CFG["cache_bs"] * 40) == 0:
        log(f"cache {i}/{n_seq} seqs ({(time.time()-t0):.0f}s, "
            f"peak RSS {rss_gb():.1f} GB)")
        save_plots()
memo_dense = torch.cat(memo_dense)[:CFG["memo_pos"]]
log(f"cache built: {P_ALL} positions in {(time.time()-t0)/60:.1f} min "
    f"(peak RSS {rss_gb():.1f} GB)")

# realized ledger (bytes/token, fully measured under the coder)
for B in CFG["budgets"]:
    RES["ledger"][f"rskd{B:g}"] = led[f"rskd{B:g}_bits"] / P_ALL / 8
    if f"rskdM{B:g}_bits" in led:
        RES["ledger"][f"rskdM{B:g}"] = led[f"rskdM{B:g}_bits"] / P_ALL / 8
    if f"rskdS{B:g}_bits" in led:
        RES["ledger"][f"rskdS{B:g}"] = led[f"rskdS{B:g}_bits"] / P_ALL / 8
    k = K_HYB[B]
    RES["ledger"][f"hyb{B:g}"] = (
        (led[f"head_bits_k{k}"] / P_ALL + k * CFG["prob_bits"]
         + CFG["scalar_bits"]) / 8
        + led[f"hyb{B:g}_resid_bits"] / P_ALL / 8)
    tk = ARMP[B]["tkr_k"]
    RES["ledger"][f"tkr{B:g}"] = (led[f"head_bits_k{tk}"] / P_ALL
                                  + tk * CFG["prob_bits"]) / 8
if BUILD_D:
    _k, _M = VARP["D"]["k"], VARP["D"]["M"]
    RES["ledger"][f"hybD{Bmin:g}"] = (
        (led[f"head_bits_k{_k}"] / P_ALL + _k * CFG["prob_bits"]
         + CFG["scalar_bits"]) / 8
        + (led["hybD_resid_bits"] / P_ALL + _M) / 8)      # +1 sign bit/id
if BUILD_M:
    _k, _M = VARP["M"]["k"], VARP["M"]["M"]
    RES["ledger"][f"hybM{Bmin:g}"] = (
        (led[f"head_bits_k{_k}"] / P_ALL + _k * CFG["prob_bits"]) / 8
        + (led["hybM_resid_bits"] / P_ALL + 8 * _M) / 8)  # +8-bit weight/id
if BUILD_C:
    _k, _M = VARP["C"]["k"], VARP["C"]["M"]
    RES["ledger"][f"hybC{Bmin:g}"] = (
        (led[f"head_bits_k{_k}"] / P_ALL + _k * CFG["prob_bits"]
         + CFG["scalar_bits"]) / 8
        + (led["hybC_resid_bits"] / P_ALL + _M) / 8   # +1 sign bit/id
        + _KMAX * _NCODE * 2 / P_ALL)                 # amortized decode table
RES["ledger"]["top64"] = led["top_head_bits"] / P_ALL / 8 \
    + TOPK_STORE * CFG["prob_bits"] / 8
RES["ledger"][f"rskd{FRESH_B:g}F"] = RES["ledger"][f"rskd{FRESH_B:g}"]
RES["ledger"]["ce"] = 0.0
log("realized bytes/token: " + "  ".join(f"{k}:{v:.1f}"
                                         for k, v in RES["ledger"].items()))

# teacher rows for the KL eval (held-out) — then the teacher can go
n_kl_seq = max(1, CFG["kl_pos"] // (L - 1) + 1)
kl_p = []
for i in range(0, n_kl_seq, CFG["cache_bs"]):
    p, _, _ = tc_rows(val_seqs[i:i + CFG["cache_bs"]])
    kl_p.append(p.to(torch.bfloat16))
kl_p = torch.cat(kl_p)[:CFG["kl_pos"]].float()
kl_seqs = val_seqs[:n_kl_seq]
del teacher, coder
if DEV == "cuda":
    torch.cuda.empty_cache()
save_plots(force=True)

# ================================================= stage 4: training arms
RES["tokens_per_epoch"] = P_ALL


def make_student():
    torch.manual_seed(CFG["seed"])          # identical init for every arm
    cfg = Qwen3Config(
        vocab_size=VOCAB_FULL, hidden_size=CFG["s_hidden"],
        num_hidden_layers=CFG["s_layers"], num_attention_heads=CFG["s_heads"],
        num_key_value_heads=CFG["s_kv_heads"], head_dim=CFG["s_head_dim"],
        intermediate_size=CFG["s_intermediate"], max_position_embeddings=2048,
        tie_word_embeddings=True, use_cache=False)
    m = AutoModelForCausalLM.from_config(cfg).to(DEV)
    return m


def _mm(mmap, rows, ncols=None):
    """Random-row read from a disk-backed payload array -> device tensor."""
    a = mmap[rows]
    if ncols is not None:
        a = a[:, :ncols]
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def kd_terms(name, lsm, rows, epoch):
    """KD loss per position (natural log) for arm `name` on a chunk.
    lsm: [c, VOCAB] fp32 log-softmax; rows: global position indices [c]."""
    if name == "ce":
        return None
    if name.startswith("rskdS"):
        B = float(name[5:])
        a, b_ = SYS_COLS[B]
        ids = torch.from_numpy(np.ascontiguousarray(
            rskdS_mm[rows][:, a:b_])).long().to(DEV)
        return -lsm.gather(1, ids).mean(1)
    if name.startswith("rskdM"):
        ids = _mm(rskd_mm, rows, ARMP[float(name[5:])]["N_ms"]).long()
        return -lsm.gather(1, ids).mean(1)
    if name.startswith("rskd"):
        B = FRESH_B if name.endswith("F") else float(name[4:].rstrip("F"))
        if name.endswith("F") and epoch > 0:
            ids = torch.from_numpy(np.ascontiguousarray(
                fresh_mm[rows][:, (epoch - 1) * N_FRESH:
                               epoch * N_FRESH])).long().to(DEV)
        else:
            ids = _mm(rskd_mm, rows, ARMP[B]["N"]).long()
        return -lsm.gather(1, ids).mean(1)
    if name.startswith("hybD"):
        k, M = VARP["D"]["k"], VARP["D"]["M"]
        hidx = _mm(top_idx_mm, rows, k).long()
        vh = head_decode(_mm(hybD_code_mm, rows))
        l1h = _mm(hybD_scal_mm, rows).float() * DELTA
        ids = _mm(hybD_ids_mm, rows, M).long()
        sg = _mm(hybD_sign_mm, rows, M).float()
        return -((vh * lsm.gather(1, hidx)).sum(1)
                 + (l1h / M) * (sg * lsm.gather(1, ids)).sum(1))
    if name.startswith("hybC"):
        k, M = VARP["C"]["k"], VARP["C"]["M"]
        hidx = _mm(top_idx_mm, rows, k).long()
        vh = CODE_CENTER[torch.arange(k, device=DEV)[None, :],
                         _mm(top_code_mm, rows, k).long()]
        l1h = _mm(hybC_scal_mm, rows).float() * DELTA
        ids = _mm(hybC_ids_mm, rows, M).long()
        sg = _mm(hybC_sign_mm, rows, M).float()
        return -((vh * lsm.gather(1, hidx)).sum(1)
                 + (l1h / M) * (sg * lsm.gather(1, ids)).sum(1))
    if name.startswith("hybM"):
        k, M = VARP["M"]["k"], VARP["M"]["M"]
        hidx = _mm(top_idx_mm, rows, k).long()
        vh = head_decode(_mm(top_code_mm, rows, k))       # floor head (= hyb)
        ids = _mm(hybM_ids_mm, rows, M).long()
        w = _mm(hybM_w_mm, rows).float() * DELTA
        return -((vh * lsm.gather(1, hidx)).sum(1)
                 + (w * lsm.gather(1, ids)).sum(1) / M)
    if name.startswith("hyb"):
        B = float(name[3:])
        k, M = K_HYB[B], ARMP[B]["M"]
        hidx = _mm(top_idx_mm, rows, k).long()
        vh = head_decode(_mm(top_code_mm, rows, k))
        l1h = _mm(scal_mm[k], rows).float() * DELTA
        ids = _mm(hyb_mm[k], rows, M).long()
        return -((vh * lsm.gather(1, hidx)).sum(1)
                 + (l1h / M) * lsm.gather(1, ids).sum(1))
    # renormalized top-k targets (tkr / top64)
    k = TOPK_STORE if name == "top64" else ARMP[float(name[3:])]["tkr_k"]
    hidx = _mm(top_idx_mm, rows, k).long()
    vh = head_decode(_mm(top_code_mm, rows, k))
    w = vh / vh.sum(1, keepdim=True).clamp_min(1e-12)
    return -(w * lsm.gather(1, hidx)).sum(1)


def chunked_loss(logits, nxt, name, rows, epoch):
    """alpha*CE + (1-alpha)*KD over flattened positions, fp32 in chunks."""
    R = logits.shape[0]
    tot = 0.0
    for a in range(0, R, CFG["logit_chunk"]):
        b = min(a + CFG["logit_chunk"], R)
        lsm = F.log_softmax(logits[a:b], dim=-1)   # logits arrive fp32
        ce = -lsm.gather(1, nxt[a:b, None]).squeeze(1)
        kd = kd_terms(name, lsm, rows[a:b], epoch)
        part = ce if kd is None else \
            CFG["alpha"] * ce + (1 - CFG["alpha"]) * kd
        tot = tot + part.sum()
    return tot / R


@torch.no_grad()
def evaluate(model):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, val_seqs.shape[0], CFG["micro_bs"]):
        b = val_seqs[i:i + CFG["micro_bs"]].to(DEV)
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            lg = model(b).logits[:, :-1, :VOCAB]
        fl = lg.float().reshape(-1, VOCAB)
        nxt = b[:, 1:].reshape(-1)
        for a in range(0, fl.shape[0], CFG["logit_chunk"]):
            e = min(a + CFG["logit_chunk"], fl.shape[0])
            lsm = F.log_softmax(fl[a:e], dim=-1)
            tot += float(-lsm.gather(1, nxt[a:e, None]).sum())
            n += e - a
    nll = tot / n
    # KL to teacher on held-out positions
    kl_tot, kn = 0.0, 0
    for i in range(0, kl_seqs.shape[0], CFG["micro_bs"]):
        b = kl_seqs[i:i + CFG["micro_bs"]].to(DEV)
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            lg = model(b).logits[:, :-1, :VOCAB]
        fl = lg.reshape(-1, VOCAB).float()
        lo = i * (L - 1)
        pt = kl_p[lo:lo + fl.shape[0]].to(DEV)
        m = pt.shape[0]
        lsm = F.log_softmax(fl[:m], dim=-1)
        kl_tot += float((pt * (pt.clamp_min(1e-30).log() - lsm)).sum())
        kn += m
        if kn >= CFG["kl_pos"]:
            break
    model.train()
    return nll, kl_tot / max(kn, 1)


@torch.no_grad()
def memo_gap(model, name, epoch):
    """sparse KD loss minus dense KD loss on fixed cache positions; fresh
    draws keep E[gap] ~ 0, memorized frozen draws push it negative."""
    if name == "ce":
        return None
    model.eval()
    P = memo_dense.shape[0]
    ns = math.ceil(P / (L - 1))          # probe rows sit in the first seqs
    b = cache_seqs[:ns].to(DEV)
    with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
        lg = model(b).logits[:, :-1, :VOCAB]
    fl = lg.float().reshape(-1, VOCAB)[:P]
    gap_tot = 0.0
    for a in range(0, P, CFG["logit_chunk"]):
        e = min(a + CFG["logit_chunk"], P)
        lsm = F.log_softmax(fl[a:e], dim=-1)
        kd = kd_terms(name, lsm, np.arange(a, e), epoch)
        dense = -(memo_dense[a:e].to(DEV).float() * lsm).sum(1)
        gap_tot += float((kd - dense).sum())
    model.train()
    return gap_tot / P


steps_per_epoch = P_ALL // ((L - 1) * CFG["micro_bs"] * CFG["grad_accum"])
total_steps = steps_per_epoch * CFG["epochs"]
log(f"training: {len(ARMS)} arms x {total_steps} steps "
    f"({CFG['micro_bs'] * CFG['grad_accum'] * (L-1)} tokens/step)")

for arm in ARMS:
    try:
        model = make_student()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                betas=(0.9, 0.95),
                                weight_decay=CFG["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / CFG["warmup_steps"],
                               0.1 + 0.45 * (1 + math.cos(
                                   math.pi * s / total_steps))))
        hist = RES["history"].setdefault(
            arm, dict(tokens=[], val_nll=[], kl=[], memo=[]))
        gstep = 0
        tarm = time.time()
        for epoch in range(CFG["epochs"]):
            perm = np.random.default_rng(1000 + epoch).permutation(n_seq)
            mb = CFG["micro_bs"]
            for s0 in range(0, n_seq - mb * CFG["grad_accum"] + 1,
                            mb * CFG["grad_accum"]):
                opt.zero_grad(set_to_none=True)
                for a in range(CFG["grad_accum"]):
                    sel = perm[s0 + a * mb: s0 + (a + 1) * mb]
                    b = cache_seqs[sel].to(DEV)
                    rows = (sel[:, None] * (L - 1)
                            + np.arange(L - 1)[None, :]).reshape(-1)
                    with torch.autocast(DEV, torch.bfloat16,
                                        enabled=DEV == "cuda"):
                        lg = model(b).logits[:, :-1, :VOCAB]
                    loss = chunked_loss(lg.float().reshape(-1, VOCAB),
                                        b[:, 1:].reshape(-1), arm, rows,
                                        epoch)
                    (loss / CFG["grad_accum"]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               CFG["grad_clip"])
                opt.step()
                sched.step()
                gstep += 1
                if gstep % CFG["eval_every"] == 0 or \
                        gstep == total_steps:
                    nll, kl = evaluate(model)
                    hist["tokens"].append(gstep * mb * CFG["grad_accum"]
                                          * (L - 1))
                    hist["val_nll"].append(nll)
                    hist["kl"].append(kl)
                    hist["memo"].append(memo_gap(model, arm, epoch))
                    _mm_ = hist["memo"][-1]
                    log(f"{arm} step {gstep}/{total_steps} "
                        f"(ep {epoch}): PPL {math.exp(nll):.2f} "
                        f"KLx {math.exp(kl):.3f} memo "
                        f"{(100 * (math.exp(_mm_) - 1)) if _mm_ is not None else float('nan'):+.2f}%")
                    save_plots()
        log(f"arm {arm} done in {(time.time()-tarm)/60:.1f} min")
        del model, opt
        if DEV == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        traceback.print_exc()
        log(f"arm {arm} FAILED — continuing")
    save_plots(force=True)

# ================================================= stage 5: verdicts + json
final = {a: h["val_nll"][-1] for a, h in RES["history"].items()
         if h["val_nll"]}
def _pct(d):
    return 100 * (math.exp(d) - 1)


print("\n" + "=" * 72)
print("CACHE-AND-TRAIN PROBE — final held-out perplexity at matched bytes")
print("=" * 72)
for a, v in sorted(final.items(), key=lambda kv: kv[1]):
    print(f"  {a:12s} PPL {math.exp(v):7.2f}   "
          f"({RES['ledger'].get(a, float('nan')):.1f} B/tok realized)")
for B in CFG["budgets"]:
    r, h = final.get(f"rskd{B:g}"), final.get(f"hyb{B:g}")
    if r and h:
        print(f"  head-to-head B={B:g}: hyb vs rskd = {_pct(h - r):+.2f}% "
              f"PPL ({'HYBRID WINS' if h < r else 'RSKD WINS'})")
for B in CFG["budgets"]:
    m, r = final.get(f"rskdM{B:g}"), final.get(f"rskd{B:g}")
    if m is not None and r is not None:
        print(f"  UPGRADE I B={B:g}: rskdM vs rskd = {_pct(m - r):+.2f}% "
              f"PPL (N {ARMP[B]['N']} -> {ARMP[B]['N_ms']} at matched bytes; "
              f"{'MULTISET WINS' if m < r else 'no gain'})")
    s = final.get(f"rskdS{B:g}")
    if s is not None and r is not None:
        line = (f"  FULL STACK B={B:g}: rskdS vs rskd = {_pct(s - r):+.2f}% "
                f"PPL (systematic+multiset, N {ARMP[B]['N']} -> "
                f"{ARMP[B]['N_sys']})")
        if m is not None:
            line += f"; design-only vs rskdM = {_pct(s - m):+.2f}%"
        print(line)
for _vt in ("hybD", "hybM", "hybC"):
    _v = final.get(f"{_vt}{Bmin:g}")
    if _v is not None and final.get(f"rskd{Bmin:g}") is not None:
        _line = (f"  variant {_vt}{Bmin:g}: vs rskd "
                 f"{_pct(_v - final[f'rskd{Bmin:g}']):+.2f}% PPL")
        if final.get(f"hyb{Bmin:g}") is not None:
            _line += f", vs hyb {_pct(_v - final[f'hyb{Bmin:g}']):+.2f}% PPL"
        print(_line)
fr = final.get(f"rskd{FRESH_B:g}F")
if fr and final.get(f"rskd{FRESH_B:g}"):
    print(f"  reuse penalty (fixed vs fresh, B={FRESH_B:g}): "
          f"{_pct(final[f'rskd{FRESH_B:g}'] - fr):+.2f}% PPL")
print("=" * 72)

with open(CFG["json_path"], "w") as fh:
    json.dump(dict(cfg={k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in CFG.items()},
                   cal=RES["cal"], varp=VARP, ledger=RES["ledger"],
                   history=RES["history"], final=final,
                   final_ppl={a: math.exp(v) for a, v in final.items()}),
              fh, indent=1,
              default=str)
save_plots(force=True)
log(f"DONE in {(time.time()-_T0)/60:.1f} min — {CFG['plot_path']}, "
    f"{CFG['json_path']}")
