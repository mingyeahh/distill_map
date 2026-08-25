# ===========================================================================
# cv_microbench.py — control-variate distillation: estimator microbenchmark
# ===========================================================================
# Experiment 1 from the plan (the cheap go/no-go gate), plus thin slices of
# Exp 2 (residual-decay curves) and Exp 6 (honest per-ID byte pricing).
# NO TRAINING — at a frozen student, every estimator in the budget-allocation
# family has closed-form bias/variance/MSE in logit space given the real
# teacher distribution p, and the full-parameter-space claims are validated
# by a modest Monte-Carlo backward-pass loop.
#
# The object under test: the distillation gradient at a cached position is
#   G = <p, f>,  f(y) = -grad_theta log q_theta(y|x)     (linear in p)
# Split p = p_hat + r (codec + residual). The additive hybrid samples
# y_1..y_M ~ s = |r|/||r||_1 and uses
#   p_tilde = p_hat + (||r||_1 / M) * sum_i sign(r(y_i)) e_{y_i}
# (one dithered scalar ||r||_1 per position, one sign bit per sample).
# Claims checked here (all formulas independently re-derived & verified):
#   (1) statistically-zero bias for hybrid & RSKD; nonzero for map / top-k
#   (2) variance law: logit-space MSE = (||r||_1^2 - ||r||_2^2)/M
#       (+ exact dithered-scalar correction, claim C7)
#   (3) matched-measured-bytes win region vs RSKD; exact threshold
#       ||r||_1 < sqrt((M/N)(1-||p||^2) + ||r||_2^2)
#   (4) f-spread ratio E_s||f||^2 / E_p||f||^2 (assumption behind the rule)
#   (5) ESS collapse for multiplicative IS; none for the additive hybrid
#   (6) per-ID code-length premium of residual-sampled IDs
#
# Byte pricing is DECODER-REALIZABLE. PRIMARY: the transmitted-LM coder
# (the pretrained model in CFG["student"]) mixed with decoded p_hat,
# g = (1-lam)*normalize(p_hat) + lam*softmax(coder logits), best lam of
# {0.1, 0.5, 1.0} per codec; top-k head IDs are priced the same way.
# SECONDARY rows: unigram mixture ("unigram") and oracle -log2 p (bound). Bias and variance are kept separate:
# sampling arms plot variance (averages away over batch); deterministic arms
# plot squared bias (persists under averaging).
#
# Usage: paste the whole file into ipython on the GPU box (best via %paste
# or `%run -i cv_microbench.py`; plain terminal paste can fight with
# auto-indent). Writes ./plots.png (refreshed at every stage boundary and at
# least once a minute inside long stages) and ./microbench_results.json.
# Runtime: ~2 min (Pythia pair, measured) to ~10 min (Qwen3 default: 3x vocab,
# 4x student) on one A100/H200, + first-run HF downloads (~10 GB for Qwen3).
# ===========================================================================
import os, time, json, math, traceback, warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", message="All-NaN")
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# ------------------------------------------------------------------ config
# Model pairs (teacher/student MUST share a tokenizer; all verified ungated):
#   Qwen/Qwen3-4B-Base -> Qwen/Qwen3-0.6B-Base   (default: strongest + most
#       popular; byte-identical tokenizer.json, vocab 151936; no intermediate
#       student checkpoints, so set student_rev_early=None)
#   EleutherAI/pythia-1.4b -> EleutherAI/pythia-160m  (research suite with 145
#       step branches: use student_rev_early="step4000" for the early-student
#       f-spread probe; weaker models)
#   HuggingFaceTB/SmolLM2-1.7B -> SmolLM2-135M   (small vocab 49152, fastest;
#       reserved in the plan for the stretch replication)
# Any CFG key can be overridden via env, e.g. DM_TEACHER=EleutherAI/pythia-1.4b
CFG = dict(
    teacher="Qwen/Qwen3-4B-Base",
    student="Qwen/Qwen3-0.6B-Base",
    student_rev_early=None,               # e.g. "step4000" with the Pythia pair
    seq_len=512,
    min_pos=32,                            # skip low-context positions
    n_seq_fit=16, n_seq_eval=24, n_seq_mc=4,
    npos_fit=4096, npos_eval=6144,
    temps=(1.0, 2.0),
    topk_list=(2, 4, 8, 16, 32, 64, 128, 256),
    d_list=(8, 16, 32, 64),
    coef_bits=8,                           # low-rank coefficient quantization
    prob_bits=10, prob_log2_step=1.0 / 48,  # top-k head prob quantization
    scalar_bits=8,                         # dithered ||r||_1 scalar
    weight_bits=8,                         # stored IS weights (mult arm)
    lam_grid=(0.1, 0.5, 1.0),              # p_hat/unigram coder mixtures
    budgets=(4.0, 8.0, 16.0, 32.0, 64.0),
    splits=(0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875),
    pareto_bytes=(2.0, 128.0, 33),
    mc_budget=16.0, mc_reps=48,
    logitmc_reps=256, logitmc_pos=512,
    fspread_pos=12, fspread_draws=32,
    seed=0,
    plot_path="./plots.png",
    json_path="./microbench_results.json",
    plot_every_s=60,
    teacher_bs=8, chunk=1024,
)
if os.environ.get("DM_SMOKE"):  # tiny-config smoke test (any small GPU / CPU)
    CFG.update(teacher="EleutherAI/pythia-70m", student="EleutherAI/pythia-14m",
               student_rev_early="step4000", seq_len=256, n_seq_fit=6,
               n_seq_eval=8, n_seq_mc=2, npos_fit=768, npos_eval=1024,
               topk_list=(4, 16, 64), d_list=(8, 16),
               budgets=(8.0, 16.0, 32.0), mc_reps=8, logitmc_reps=64,
               logitmc_pos=128, fspread_pos=3, fspread_draws=16,
               plot_every_s=20, teacher_bs=4)
for _k in list(CFG):   # per-key env overrides, e.g. DM_TEACHER=... DM_MC_REPS=24
    _v = os.environ.get("DM_" + _k.upper())
    if _v is not None:
        try:
            CFG[_k] = json.loads(_v)
        except (json.JSONDecodeError, ValueError):
            CFG[_k] = _v

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TDTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
torch.manual_seed(CFG["seed"])
RNG = np.random.default_rng(CFG["seed"])

RES = {}          # everything the plots / json read
_T0 = time.time()
_LAST_PLOT = [0.0]


def log(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


DELTA = 2.0 / 2 ** CFG["scalar_bits"]

# unit test the dithered scalar quantizer (claim C6): E[Q(x)] = x, linear domain
_x = torch.rand(64, dtype=torch.float64) * 2
_qm = (DELTA * torch.floor(_x[None, :] / DELTA
                           + torch.rand(200_000, 64, dtype=torch.float64))).mean(0)
_err = float((_qm - _x).abs().max())
assert _err < 4 * DELTA / math.sqrt(200_000), f"dither quantizer biased: {_err}"
log(f"dither self-test passed (max |E[Q(x)]-x| = {_err:.2e})")

# ------------------------------------------------------------------ plotting
# fixed color per estimator entity across every panel
C = dict(rskd="#2a78d6", hyb_lr="#eb6834", hyb_tk="#1baf7a", map="#eda100",
         tkt="#e87ba4", mult="#e34948", exact="#0b0b0b",
         ink="#0b0b0b", ink2="#52514e", muted="#898781",
         grid="#e1e0d9", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
    "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"],
    "xtick.color": C["muted"], "ytick.color": C["muted"],
    "text.color": C["ink"], "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "legend.fontsize": 7.5, "axes.titlesize": 10,
    "lines.linewidth": 1.8,
})


def _panel_resid(ax):
    for fam, col, mk in [("lowrank", C["hyb_lr"], "s"), ("topk", C["hyb_tk"], "o")]:
        for T, ls in [(1.0, "-"), (2.0, "--")]:
            pts = sorted((c["bytes_code"], c["l1_mean"]) for c in RES["resid"]
                         if c["family"] == fam and c["T"] == T)
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, ls, color=col, marker=mk, ms=4,
                        label=f"{fam} T={T:g}")
    ax.axhline(0.35, color=C["muted"], lw=0.8, ls=":")
    ax.text(0.02, 0.36, "even-split rule-of-thumb 0.35", fontsize=7,
            color=C["muted"], transform=ax.get_yaxis_transform())
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("codec rate R (bytes/token, measured)")
    ax.set_ylabel(r"$E_x\,\Vert p-\hat p_R\Vert_1$   (held-out positions)")
    ax.set_title("1. Residual decay (collapse law)")
    ax.legend(loc="lower left", ncol=2)


def _panel_pareto(ax, T):
    d = RES["pareto"][T]
    if T == 1.0:
        ax.plot(d["B"], d["rskd"], color=C["rskd"], label="RSKD (var)")
        ax.plot(d["B"], d["rskd_oracle"], color=C["rskd"], lw=1.0, ls=":",
                alpha=0.7, label="RSKD oracle-coded bound")
    else:   # the incumbent's cache is always drawn at T=1
        ax.plot(d["B"], d["rskd_reuse"], color=C["rskd"], ls="--", lw=1.5,
                label=r"RSKD T1-cache reuse (bias$^2$+var)")
        ax.plot(d["B"], d["rskd_is"], color=C["rskd"],
                label="RSKD T1-cache + IS wts (var)")
        ax.plot(d["B"], d["rskd"], color=C["rskd"], lw=0.9, ls=":", alpha=0.6,
                label="re-drawn at T (reference only)")
    if np.isfinite(d["hyb_lr"]).any():
        ax.plot(d["B"], d["hyb_lr"], color=C["hyb_lr"],
                label="hybrid low-rank (var)")
    if np.isfinite(d["hyb_tk"]).any():
        ax.plot(d["B"], d["hyb_tk"], color=C["hyb_tk"],
                label="hybrid top-k (var)")
    if np.isfinite(d["mult"]).any():
        ax.plot(d["B"], d["mult"], color=C["mult"], label="multiplicative IS (var)")
    ax.plot(d["map_x"], d["map_y"], "x", color=C["map"], ms=6, mew=1.8,
            label=r"pure map (bias$^2$, persists)")
    ax.plot(d["tkt_x"], d["tkt_y"], "+", color=C["tkt"], ms=7, mew=1.8,
            label=r"top-k target (bias$^2$, persists)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("total budget (bytes/token, decoder-realizable pricing)")
    ax.set_ylabel(r"logit-space $E\Vert\tilde p-p\Vert_2^2$ per token")
    ax.set_title(f"{'2' if T == 1.0 else '3'}. Error vs bytes (T={T:g})"
                 f"{'' if T == 1.0 else '  [stress cell]'} — variance averages"
                 " over batch, bias does not")
    ax.legend(loc="lower left")


def _panel_win(ax):
    d = RES["win"]
    g1 = np.log2(d[1.0])              # [n_budgets, n_splits]
    fin = np.isfinite(g1)
    lim = np.nanmax(np.abs(g1[fin])) if fin.any() else 1.0
    im = ax.imshow(g1, cmap="RdBu_r", origin="lower", aspect="auto",
                   norm=TwoSlopeNorm(vcenter=0, vmin=-max(lim, .1),
                                     vmax=max(lim, .1)))
    ax.set_xticks(range(len(CFG["splits"])))
    ax.set_xticklabels([f"{s:g}" for s in CFG["splits"]])
    ax.set_yticks(range(len(CFG["budgets"])))
    ax.set_yticklabels([f"{b:g}" for b in CFG["budgets"]])
    for i in range(g1.shape[0]):
        for j in range(g1.shape[1]):
            if np.isfinite(g1[i, j]):
                ax.text(j, i, f"{2**g1[i,j]:.2g}", ha="center", va="center",
                        fontsize=6.5, color=C["ink"])
    if 2.0 in d and np.isfinite(d[2.0]).any():
        ax.contour(np.log2(d[2.0]), levels=[0.0], colors=[C["ink"]],
                   linestyles="--", linewidths=1.2)
    ax.set_xlabel(r"split $\rho = R/B$  (0 = RSKD exactly)")
    ax.set_ylabel("budget B (bytes/token)")
    ax.set_title("4. Win map: MSE hybrid/RSKD, transmitted-LM coder pricing\n"
                 "(blue = hybrid wins; cells T=1; dashed = T=2 break-even\n"
                 "vs T1-drawn-cache baseline)")
    ax.grid(False)
    plt.colorbar(im, ax=ax, label="log2 ratio", fraction=0.045)


def _panel_bias(ax):
    d = RES["parammc"]
    names = list(d.keys())
    colkey = dict(rskd=C["rskd"], hyb=C["hyb_lr"], mult=C["mult"],
                  map=C["map"], topk=C["tkt"])
    for i, n in enumerate(names):
        e = d[n]
        col = next((v for k, v in colkey.items() if n.startswith(k)), C["ink2"])
        ax.bar(i, e["rel_rmse"], 0.62, color=col, alpha=0.85)
        ax.plot([i - 0.31, i + 0.31], [max(e["rel_bias"], 1e-6)] * 2,
                color=C["ink"], lw=1.6)
        if e["bias_floor"] > 0:
            ax.plot([i - 0.31, i + 0.31], [e["bias_floor"]] * 2,
                    color=C["ink"], lw=1.0, ls=":")
        ax.text(i, e["rel_rmse"] * 1.12, f"cos {e['cos']:.3f}", fontsize=6,
                ha="center", color=C["ink2"], rotation=90)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel(r"full-param, relative to $\Vert G\Vert$")
    ax.set_title("5. Param-space MC @ B=%.0f B/tok: RMSE (bar), bias (solid),\n"
                 "zero-bias noise floor (dotted); bias at floor = undetectable"
                 % CFG["mc_budget"])


def _panel_varlaw(ax):
    d = RES["varlaw"]
    pp = d.get("perpos")
    if pp is not None:
        ax.plot(pp[0], pp[1], ".", color=C["muted"], ms=2.5, alpha=0.4,
                label="per-position (one config)")
    for e in d["configs"]:
        ax.plot(e["analytic"], e["empirical"], "o", color=e["color"], ms=6,
                mew=0.8, mec=C["surface"])
    for e in d.get("lastlayer", []):
        ax.plot(e["analytic"], e["empirical"], "*", color=e["color"], ms=12,
                mec=C["surface"], mew=0.6)
    v = [x for e in d["configs"] for x in (e["analytic"], e["empirical"])]
    lo, hi = min(v), max(v)
    ax.plot([lo, hi], [lo, hi], color=C["ink"], lw=0.8, ls="--", label="y = x")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("analytic (dots: logit-space; stars: last-layer Gram)")
    ax.set_ylabel("empirical (Monte-Carlo)")
    ax.set_title("6. Variance law: measured vs predicted")
    ax.legend(loc="upper left")


def _panel_wincond(ax):
    d = RES["wincond"]
    for e in d["entries"]:
        ax.hist(np.log10(np.clip(e["ratio"], 1e-9, None)), bins=45,
                histtype="step", lw=1.6, color=e["color"],
                ls="-" if e["T"] == 1.0 else "--", label=e["label"])
    ax.axvline(0.0, color=C["ink"], lw=1.0)
    ax.text(0.02, 0.02, d["note"], fontsize=6.4, family="monospace",
            color=C["ink2"], transform=ax.transAxes, va="bottom")
    ax.set_xlabel("log10( var hybrid / var RSKD ) per position, B=%g B/tok"
                  % CFG["mc_budget"])
    ax.set_ylabel("positions")
    ax.set_title("7. Win condition per position (left of 0 = hybrid wins)")
    ax.legend(loc="upper right")


def _panel_fspread(ax):
    d = RES["fspread"]
    r = d["lastlayer_ratio"]
    ax.hist(np.log2(np.clip(r, 1e-6, None)), bins=50, color=C["rskd"],
            alpha=0.55, label="last-layer analytic (all positions)")
    XCAP = 6.0   # display cap; outliers pile at the right edge, counted below
    for e in d.get("fullnet", []):
        xs = np.log2(np.clip(e["ratios"], 1e-6, None))
        ncl = int((xs > XCAP).sum())
        lab = e["label"] + (f" ({ncl} beyond cap)" if ncl else "")
        ax.plot(np.minimum(xs, XCAP), np.full(len(xs), e["y"]), "o", ms=6,
                color=e["color"], mec=C["surface"], mew=0.6, label=lab)
    ax.set_xlim(-3.2, XCAP + 0.4)
    ax.axvline(0.0, color=C["ink"], lw=0.8, ls="--")
    med = float(np.median(r))
    ax.axvline(np.log2(max(med, 1e-9)), color=C["rskd"], lw=1.2)
    ax.set_xlabel(r"log2  $E_{s}\Vert f\Vert^2 / E_{p}\Vert f\Vert^2$")
    ax.set_ylabel("positions")
    ax.set_title("8. f-spread: are residual-sampled tokens gradient-costly?\n"
                 f"last-layer median {med:.2f}; >1 shrinks the win region")
    ax.legend(loc="upper right")


def _panel_pricing(ax):
    d = RES["pricing"]
    for fam, col, mk in [("lowrank", C["hyb_lr"], "s"), ("topk", C["hyb_tk"], "o")]:
        for T, ls in [(1.0, "-"), (2.0, "--")]:
            pts = sorted((c["bytes_code"], c["idbits_coder_mean"])
                         for c in RES["resid"]
                         if c["family"] == fam and c["T"] == T)
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, ls, color=col, marker=mk, ms=4,
                        label=f"resid IDs, {fam} T={T:g}")
    b1 = d["rskd_bits_real"][1.0]
    ax.axhline(b1, color=C["rskd"], lw=1.4)
    ax.text(0.02, b1 * 1.02, "RSKD IDs (T=1 cache)", fontsize=7,
            color=C["rskd"], transform=ax.get_yaxis_transform())
    ax.axhline(b1 + CFG["weight_bits"], color=C["rskd"], lw=1.4, ls="--")
    ax.text(0.02, (b1 + CFG["weight_bits"]) * 1.02,
            "T1 cache + IS weight (used at T=2)", fontsize=7, color=C["rskd"],
            transform=ax.get_yaxis_transform())
    bc = d["rskd_bits_coder"][1.0]
    ax.axhline(bc, color=C["exact"], lw=1.2, ls="-.")
    ax.text(0.02, bc * 1.02, "RSKD IDs, transmitted-LM coder (PRIMARY)",
            fontsize=7, color=C["exact"], transform=ax.get_yaxis_transform())
    ax.axhline(d["rskd_bits_oracle"][1.0], color=C["rskd"], lw=0.9, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("codec rate R (bytes/token)")
    ax.set_ylabel("bits per sampled ID")
    ax.set_title("9. Honest bytes: realizable coder (solid/dashed),\n"
                 "oracle $-\\log_2 p$ bound (dotted)")
    ax.legend(loc="upper right")


PANELS = [_panel_resid, lambda ax: _panel_pareto(ax, 1.0),
          lambda ax: _panel_pareto(ax, 2.0), _panel_win, _panel_bias,
          _panel_varlaw, _panel_wincond, _panel_fspread, _panel_pricing]


def save_plots(force=False):
    if not force and time.time() - _LAST_PLOT[0] < CFG["plot_every_s"]:
        return
    _LAST_PLOT[0] = time.time()
    fig, axes = plt.subplots(3, 3, figsize=(20, 13.5))
    for ax, panel in zip(axes.ravel(), PANELS):
        try:
            panel(ax)
        except Exception:
            ax.text(0.5, 0.5, "pending...", ha="center", va="center",
                    color=C["muted"], fontsize=12, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(
        f"Control-variate distillation microbenchmark — {CFG['teacher']} -> "
        f"{CFG['student']}, wikitext-103 val, {CFG['npos_eval']} positions | "
        f"transmitted-LM coder byte pricing  [{time.time() - _T0:.0f}s]",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(CFG["plot_path"], dpi=110)
    plt.close(fig)
    log(f"plots -> {CFG['plot_path']}")


# =========================================================== stage 1: data
log(f"device={DEV}  teacher={CFG['teacher']}  student={CFG['student']}")
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained(CFG["teacher"])


def load_corpus_text():
    from datasets import load_dataset
    tried = [("Salesforce/wikitext", "wikitext-103-raw-v1", "validation"),
             ("Salesforce/wikitext", "wikitext-2-raw-v1", "test"),
             ("wikitext", "wikitext-103-raw-v1", "validation")]
    for a, b, c in tried:
        try:
            ds = load_dataset(a, b, split=c)
            txt = "\n".join(ds["text"])
            if len(txt) > 100_000:
                log(f"corpus: {a}/{b}:{c}  ({len(txt)/1e6:.1f}M chars)")
                return txt
        except Exception as e:
            log(f"dataset {a}/{b} failed: {type(e).__name__}: {e}")
    raise RuntimeError("could not load any wikitext variant")


text = load_corpus_text()
ids_stream = tok(text[:3_000_000], return_attention_mask=False)["input_ids"]
L = CFG["seq_len"]
N_SEQ = CFG["n_seq_fit"] + CFG["n_seq_eval"] + CFG["n_seq_mc"]
starts = np.linspace(0, len(ids_stream) - L - 1, N_SEQ).astype(int)
seqs = torch.tensor([ids_stream[s:s + L] for s in starts], dtype=torch.long)
seq_fit = seqs[:CFG["n_seq_fit"]]
seq_ev = seqs[CFG["n_seq_fit"]:CFG["n_seq_fit"] + CFG["n_seq_eval"]]
seq_mc = seqs[-CFG["n_seq_mc"]:]

def load_lm(repo, dt, revision=None):
    kw = dict(revision=revision) if revision else {}
    try:
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=dt, **kw)
    except TypeError:   # older transformers
        m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt, **kw)
    return m.to(DEV).eval()


teacher = load_lm(CFG["teacher"], TDTYPE)
teacher.requires_grad_(False)
# Pythia pads logits to 50304 but only ids < len(tok)=50277 are real tokens;
# the padding rows are untrained and would poison residual sampling. All
# distributions are restricted (renormalized) to the real-token slice.
VOCAB = min(len(tok), teacher.config.vocab_size)
log(f"teacher loaded: {sum(p.numel() for p in teacher.parameters())/1e6:.0f}M "
    f"params, using {VOCAB}/{teacher.config.vocab_size} logit rows")

# unigram coder fit ONLY on the fit region of the stream (held out from eval)
_fit_end = int(starts[CFG["n_seq_fit"]]) if N_SEQ > CFG["n_seq_fit"] else len(ids_stream)
cnt = np.bincount(np.asarray(ids_stream[:_fit_end]),
                  minlength=VOCAB).astype(np.float64) + 1.0
UNIG_P = torch.tensor(cnt / cnt.sum(), dtype=torch.float32, device=DEV)
BITS_UNIG = -UNIG_P.log2()


def sample_positions(n_seqs, npos):
    cand = [(s, t) for s in range(n_seqs) for t in range(CFG["min_pos"], L - 1)]
    take = RNG.choice(len(cand), size=min(npos, len(cand)), replace=False)
    return torch.tensor([cand[i] for i in sorted(take)], dtype=torch.long,
                        device=DEV)


@torch.no_grad()
def gather_rows(model, sq, pos, hidden=False, bs=None):
    """Forward `model` over sequences sq [n,L]; return fp32 logit rows at
    (seq, t) positions `pos` [m,2]; optionally ||h||^2 of the final hidden."""
    bs = bs or CFG["teacher_bs"]
    Z = torch.empty(len(pos), VOCAB, dtype=torch.float32, device=DEV)
    H2 = torch.empty(len(pos), dtype=torch.float32, device=DEV) if hidden else None
    for i in range(0, sq.shape[0], bs):
        out = model(sq[i:i + bs].to(DEV), use_cache=False,
                    output_hidden_states=hidden)
        m = (pos[:, 0] >= i) & (pos[:, 0] < i + bs)
        sel = pos[m]
        Z[m] = out.logits[sel[:, 0] - i, sel[:, 1], :VOCAB].float()
        if hidden:
            h = out.hidden_states[-1]
            H2[m] = h[sel[:, 0] - i, sel[:, 1]].float().pow(2).sum(-1)
        del out
    return Z, H2


pos_fit = sample_positions(CFG["n_seq_fit"], CFG["npos_fit"])
pos_ev = sample_positions(CFG["n_seq_eval"], CFG["npos_eval"])
t0 = time.time()
Zt_fit, _ = gather_rows(teacher, seq_fit, pos_fit)
Zt_ev, _ = gather_rows(teacher, seq_ev, pos_ev)
log(f"teacher logits collected ({time.time()-t0:.1f}s): "
    f"fit {tuple(Zt_fit.shape)}, eval {tuple(Zt_ev.shape)}")

student = load_lm(CFG["student"], torch.float32)
# with tied embeddings, lm_head.weight.grad mixes in the embedding-path
# gradient, so the last-layer Gram check is only run for untied students
TIED = bool(getattr(student.config, "tie_word_embeddings", False))
Zq_ev, H2_ev = gather_rows(student, seq_ev, pos_ev, hidden=True)
log(f"student (main) logits collected: {tuple(Zq_ev.shape)}"
    + ("  [tied embeddings]" if TIED else ""))
save_plots(force=True)

# ================================================= stage 2: codec families
NE = Zt_ev.shape[0]
CH = max(256, int(CFG["chunk"] * 50304 / VOCAB))   # constant memory per chunk


def rowcenter(z):
    # remove the softmax-invariant all-ones direction so PCA components are
    # not wasted on gauge freedom (critique fix)
    return z - z.mean(1, keepdim=True)


mu = rowcenter(Zt_fit).mean(0)
X = rowcenter(Zt_fit) - mu
_q = max(CFG["d_list"]) + 16
_, _, PCA_V = torch.pca_lowrank(X, q=min(_q, min(X.shape) - 1), niter=4)
c_fit = X @ PCA_V
sig_d = c_fit.std(0).clamp_min(1e-6)
step_d = (8.0 * sig_d) / (2 ** CFG["coef_bits"])   # uniform quant over +-4 sigma
del X, c_fit


def make_phat_lowrank(d):
    Vd = PCA_V[:, :d].contiguous()

    def phat(z_chunk, p_chunk, T):
        c = (rowcenter(z_chunk) - mu) @ Vd
        lo, hi = -2 ** (CFG["coef_bits"] - 1), 2 ** (CFG["coef_bits"] - 1) - 1
        cq = torch.clamp(torch.round(c / step_d[:d]), lo, hi) * step_d[:d]
        zr = mu + cq @ Vd.T
        return F.softmax(zr / T, dim=-1)
    return phat


def make_phat_topk(k):
    LS = CFG["prob_log2_step"]

    def phat(z_chunk, p_chunk, T):
        vals, ix = p_chunk.topk(k, dim=1)
        c = torch.ceil(-vals.clamp_min(1e-30).log2() / LS)
        c = c.clamp(0, 2 ** CFG["prob_bits"] - 1)
        vh = torch.minimum(torch.exp2(-c * LS), vals)  # floor in prob => r >= 0
        ph = torch.zeros_like(p_chunk)
        ph.scatter_(1, ix, vh)
        return ph
    return phat


def make_phat_null():
    def phat(z_chunk, p_chunk, T):
        return torch.zeros_like(p_chunk)
    return phat


def make_phat_unig():
    def phat(z_chunk, p_chunk, T):
        return UNIG_P[None, :].expand_as(p_chunk).contiguous()
    return phat


def builder_fn(cod):
    fam, prm = cod["phat_builder"]
    return dict(null=make_phat_null, unig=make_phat_unig)[fam]() \
        if fam in ("null", "unig") else \
        dict(lowrank=make_phat_lowrank, topk=make_phat_topk)[fam](prm)


def codec_scalars(phat_fn, T, Zt=Zt_ev, Zq=Zq_ev, full_support=False,
                  want_topk_tgt=None):
    """Chunked pass computing every per-position scalar the sweep needs."""
    keys = ["l1", "l2sq", "sumr", "absr_q", "r_q", "idbits_oracle",
            "rsq_over_p", "var_def", "chi2", "chi2_max", "idbits_shat",
            "tkt_mse", "headbits"]
    acc = {k: [] for k in keys}
    lam_acc = {lam: [] for lam in CFG["lam_grid"]}
    lam_acc_coder = {lam: [] for lam in CFG["lam_grid"]}
    lam_acc_shat = {lam: [] for lam in CFG["lam_grid"]}
    lam_acc_shat_c = {lam: [] for lam in CFG["lam_grid"]}
    sumvec = torch.zeros(VOCAB, dtype=torch.float64, device=DEV)
    n = Zt.shape[0]
    for i in range(0, n, CH):
        z = Zt[i:i + CH]
        p = F.softmax(z / T, dim=-1)
        q = F.softmax(Zq[i:i + CH] / T, dim=-1)
        ph = phat_fn(z, p, T)
        r = p - ph
        ar = r.abs()
        l1 = ar.sum(1)
        l1c = l1.clamp_min(1e-12)
        bitsp = -p.clamp_min(1e-30).log2()
        acc["l1"].append(l1)
        acc["l2sq"].append((r * r).sum(1))
        acc["sumr"].append(r.sum(1))
        acc["absr_q"].append((ar * q).sum(1))
        acc["r_q"].append((r * q).sum(1))
        acc["idbits_oracle"].append((ar * bitsp).sum(1) / l1c)
        acc["rsq_over_p"].append((r * r / p.clamp_min(1e-30)).sum(1))
        sig = 0.5 * ar / l1c[:, None] + 0.5 * p
        acc["var_def"].append((r * r / sig.clamp_min(1e-30)).sum(1)
                              - (r * r).sum(1))
        sumvec += r.sum(0).double()
        # decoder-realizable ID pricing: g = (1-lam)*shat + lam*unigram
        # (the decoder holds p_hat, hence shat; lam chosen once per codec)
        shat = ph / ph.sum(1, keepdim=True).clamp_min(1e-38)
        qc = F.softmax(Zq[i:i + CH], dim=-1)   # transmitted-LM coder (T=1)
        for lam in CFG["lam_grid"]:
            g = (1 - lam) * shat + lam * UNIG_P[None, :]
            nlg = -g.clamp_min(1e-38).log2()
            lam_acc[lam].append((ar * nlg).sum(1) / l1c)
            gc = (1 - lam) * shat + lam * qc
            nlgc = -gc.clamp_min(1e-38).log2()
            lam_acc_coder[lam].append((ar * nlgc).sum(1) / l1c)
            if full_support:
                lam_acc_shat[lam].append((shat * nlg).sum(1))
                lam_acc_shat_c[lam].append((shat * nlgc).sum(1))
        if full_support:
            ratio = p * p / ph.clamp_min(1e-38)
            acc["chi2"].append(ratio.sum(1))
            acc["chi2_max"].append(ratio.max(1).values)
            acc["idbits_shat"].append((shat * bitsp).sum(1))  # oracle bound
        if want_topk_tgt is not None:
            vals, ix = p.topk(want_topk_tgt, dim=1)
            tgt = torch.zeros_like(p).scatter_(
                1, ix, vals / vals.sum(1, keepdim=True))
            acc["tkt_mse"].append(((tgt - p) ** 2).sum(1))
            # head IDs priced under the transmitted-LM coder (primary pricing)
            acc["headbits"].append(
                (-qc.clamp_min(1e-38).log2()).gather(1, ix).mean(1))
    out = {}
    for k in keys:
        if acc[k]:
            out[k] = torch.cat(acc[k]).cpu().numpy().astype(np.float64)
    lam_means = {lam: float(torch.cat(v).mean()) for lam, v in lam_acc.items()}
    best_lam = min(lam_means, key=lam_means.get)
    out["idbits_real"] = torch.cat(lam_acc[best_lam]).cpu().numpy().astype(np.float64)
    out["best_lam"] = best_lam
    cm = {lam: float(torch.cat(v).mean()) for lam, v in lam_acc_coder.items()}
    bc = min(cm, key=cm.get)
    out["idbits_coder"] = torch.cat(lam_acc_coder[bc]).cpu().numpy().astype(np.float64)
    out["best_lam_coder"] = bc
    if full_support:   # realizable price for ids the mult arm draws from shat
        sm = {lam: float(torch.cat(v).mean()) for lam, v in lam_acc_shat.items()}
        out["idbits_shat_real_mean"] = min(sm.values())
        sc_ = {lam: float(torch.cat(v).mean())
               for lam, v in lam_acc_shat_c.items()}
        out["idbits_shat_coder_mean"] = min(sc_.values())
    # correlated-bias index: ||mean_x r||_2 / mean_x ||r||_2 (1 = fully systematic)
    out["bias_corr"] = float((sumvec / n).norm()
                             / max(np.sqrt(out["l2sq"]).mean(), 1e-12))
    return out


CODECS = []
BASE = {}
for T in CFG["temps"]:
    bkeys = ["p_l2sq", "Ep_bits", "Ep_bits_unig", "Ep_bits_coder", "p_q",
             "normq2"]
    if T != 1.0:
        # the incumbent's cache is drawn ONCE at T=1; these terms price its
        # two realizable uses at temperature T: unit-weight reuse (biased by
        # p_1 - p_T) and stored-IS-weight correction (chi2(p_T||p_1) variance)
        bkeys += ["cross_l2", "chi2_t1"]
    accs = {k: [] for k in bkeys}
    for i in range(0, NE, CH):
        p = F.softmax(Zt_ev[i:i + CH] / T, dim=-1)
        q = F.softmax(Zq_ev[i:i + CH] / T, dim=-1)
        accs["p_l2sq"].append((p * p).sum(1))
        accs["Ep_bits"].append((p * (-p.clamp_min(1e-30).log2())).sum(1))
        accs["Ep_bits_unig"].append((p * BITS_UNIG).sum(1))
        qc = F.softmax(Zq_ev[i:i + CH], dim=-1)   # coder at its natural T=1
        accs["Ep_bits_coder"].append(
            (p * (-qc.clamp_min(1e-38).log2())).sum(1))
        accs["p_q"].append((p * q).sum(1))
        accs["normq2"].append((q * q).sum(1))
        if T != 1.0:
            p1 = F.softmax(Zt_ev[i:i + CH], dim=-1)
            accs["cross_l2"].append(((p - p1) ** 2).sum(1))
            accs["chi2_t1"].append((p * p / p1.clamp_min(1e-30)).sum(1))
    BASE[T] = {k: torch.cat(v).cpu().numpy().astype(np.float64)
               for k, v in accs.items()}

    # null codec (p_hat = 0): the hybrid on it IS RSKD — the sanity anchor
    sc = codec_scalars(make_phat_null(), T)
    CODECS.append(dict(name=f"null_T{T:g}", family="null", T=T, param=0,
                       bytes_code=0.0, signfree=True, scalarfree=True,
                       phat_builder=("null", 0), **sc))
    # unigram codec: 0 marginal bytes; demonstrates "unbiased for ANY p_hat"
    sc = codec_scalars(make_phat_unig(), T, full_support=True)
    CODECS.append(dict(name=f"unig_T{T:g}", family="unig", T=T, param=0,
                       bytes_code=0.0, signfree=False, scalarfree=False,
                       phat_builder=("unig", 0), **sc))
    for d in CFG["d_list"]:
        sc = codec_scalars(make_phat_lowrank(d), T, full_support=True)
        CODECS.append(dict(name=f"lr{d}_T{T:g}", family="lowrank", T=T, param=d,
                           bytes_code=d * CFG["coef_bits"] / 8.0, signfree=False,
                           scalarfree=False, phat_builder=("lowrank", d), **sc))
    for k in CFG["topk_list"]:
        sc = codec_scalars(make_phat_topk(k), T, want_topk_tgt=k)
        by = k * (CFG["prob_bits"] + float(sc["headbits"].mean())) / 8.0
        CODECS.append(dict(name=f"tk{k}_T{T:g}", family="topk", T=T, param=k,
                           bytes_code=by, signfree=True, scalarfree=False,
                           phat_builder=("topk", k), **sc))
    log(f"codecs done for T={T:g}")

for c in CODECS:
    c["l1_mean"] = float(c["l1"].mean())
    c["idbits_real_mean"] = float(c["idbits_real"].mean())
    c["idbits_coder_mean"] = float(c["idbits_coder"].mean())
    c["idbits_oracle_mean"] = float(c["idbits_oracle"].mean())

# codec generalization: train-vs-heldout residual for the low-rank family
for c in CODECS:
    if c["family"] == "lowrank" and c["T"] == 1.0:
        fn = builder_fn(c)
        tot, nfit = 0.0, Zt_fit.shape[0]
        for i in range(0, nfit, CH):
            z = Zt_fit[i:i + CH]
            p = F.softmax(z, dim=-1)
            tot += float((p - fn(z, p, 1.0)).abs().sum())
        c["l1_train_mean"] = tot / nfit
        log(f"{c['name']}: l1 train {c['l1_train_mean']:.3f} vs held-out "
            f"{c['l1_mean']:.3f} | bias_corr {c['bias_corr']:.3f} "
            f"| best_lam {c['best_lam']}")

RES["resid"] = CODECS
RES["pricing"] = dict(
    rskd_bits_real={T: float(BASE[T]["Ep_bits_unig"].mean()) for T in CFG["temps"]},
    rskd_bits_coder={T: float(BASE[T]["Ep_bits_coder"].mean()) for T in CFG["temps"]},
    rskd_bits_oracle={T: float(BASE[T]["Ep_bits"].mean()) for T in CFG["temps"]})
log("residual l1 (held-out): " + "  ".join(
    f"{c['name']}:{c['l1_mean']:.3f}" for c in CODECS
    if c["family"] in ("lowrank", "topk", "unig")))
save_plots(force=True)

# ====================================== stage 3: closed-form byte-matched sweep
def hybrid_mse_arr(cod, M):
    """Per-position E||p_tilde - p||^2 for the additive hybrid, M samples,
    incl. exact dithered-scalar variance (verified claims C2 + C7)."""
    l1, l2 = cod["l1"], cod["l2sq"]
    if cod["scalarfree"]:
        s2 = 0.0
    else:
        th = np.mod(l1 / DELTA, 1.0)
        s2 = DELTA ** 2 * th * (1 - th)
    l1sq = np.clip(l1, 1e-12, None) ** 2
    per = (l1 ** 2 + s2) * (1.0 / M + (1 - 1.0 / M) * l2 / l1sq) - l2
    return np.clip(per, 0, None)


def hybrid_mse_at_M(cod, M):
    return float(hybrid_mse_arr(cod, M).mean())


def hybrid_M_for_budget(cod, B, pricing="real"):
    idb = cod[f"idbits_{pricing}_mean"] + (0.0 if cod["signfree"] else 1.0)
    over = cod["bytes_code"] + (0.0 if cod["scalarfree"] else CFG["scalar_bits"] / 8)
    return (B - over) * 8.0 / max(idb, 1e-9)


def mult_mse_curve(cod, B_arr):
    idb = cod["idbits_shat_coder_mean"] + CFG["weight_bits"]
    M = (np.asarray(B_arr) - cod["bytes_code"]) * 8.0 / idb
    base = float((cod["chi2"] - BASE[cod["T"]]["p_l2sq"]).mean())
    return np.where(M >= 1.0, base / np.clip(M, 1e-9, None), np.nan)


def rskd_t1cache_mse(T, B_arr, pricing="real"):
    """The incumbent at temperature T != 1: its N ids were cached from p_1.
    'reuse' = unit weights (unbiased for p_1, biased for p_T);
    'is'    = stored 8-bit weights p_T/p_1 (unbiased, chi2(p_T||p_1) var);
    'best'  = elementwise better of the two. All decoder-realizable."""
    b1, bT = BASE[1.0], BASE[T]
    bits1 = float({"real": b1["Ep_bits_unig"], "coder": b1["Ep_bits_coder"],
                   "oracle": b1["Ep_bits"]}[pricing].mean())
    B_arr = np.asarray(B_arr, dtype=float)
    N_re = B_arr * 8.0 / bits1
    mse_re = np.where(N_re >= 1.0,
                      float(bT["cross_l2"].mean())
                      + float((1.0 - b1["p_l2sq"]).mean())
                      / np.clip(N_re, 1e-9, None), np.nan)
    N_is = B_arr * 8.0 / (bits1 + CFG["weight_bits"])
    mse_is = np.where(N_is >= 1.0,
                      float((bT["chi2_t1"] - bT["p_l2sq"]).mean())
                      / np.clip(N_is, 1e-9, None), np.nan)
    return dict(reuse=mse_re, is_=mse_is, best=np.fmin(mse_re, mse_is))


B_grid = np.geomspace(*CFG["pareto_bytes"][:2], int(CFG["pareto_bytes"][2]))
RES["pareto"] = {}
RES["win"] = {}
RES["win_oracle"] = {}
for T in CFG["temps"]:
    cods = [c for c in CODECS if c["T"] == T]
    null_cod = next(c for c in cods if c["family"] == "null")

    def hyb_curve(cs, pricing="real"):
        out = np.full(len(B_grid), np.nan)
        for i, B in enumerate(B_grid):
            best = np.inf
            for c in cs:
                M = hybrid_M_for_budget(c, B, pricing)
                if M >= 1.0:
                    best = min(best, hybrid_mse_at_M(c, M))
            out[i] = best if np.isfinite(best) else np.nan
        return out

    lr = [c for c in cods if c["family"] == "lowrank"]
    tk = [c for c in cods if c["family"] == "topk"]
    mult_c = (np.nanmin(np.stack([mult_mse_curve(c, B_grid) for c in lr]), axis=0)
              if lr else np.full(len(B_grid), np.nan))
    extra = {}
    if T != 1.0:
        cur = rskd_t1cache_mse(T, B_grid, "coder")
        extra = dict(rskd_reuse=cur["reuse"], rskd_is=cur["is_"])
    RES["pareto"][T] = dict(
        B=B_grid, rskd=hyb_curve([null_cod], "coder"),
        rskd_oracle=hyb_curve([null_cod], "oracle"),
        hyb_lr=hyb_curve(lr, "coder"), hyb_tk=hyb_curve(tk, "coder"),
        mult=mult_c,
        map_x=[c["bytes_code"] for c in lr],
        map_y=[float(c["l2sq"].mean()) for c in lr],
        tkt_x=[c["bytes_code"] for c in tk],
        tkt_y=[float(c["tkt_mse"].mean()) for c in tk], **extra)

    RES.setdefault("win_unigram", {})
    for pricing, store in [("coder", RES["win"]),
                           ("real", RES["win_unigram"]),
                           ("oracle", RES["win_oracle"])]:
        grid = np.full((len(CFG["budgets"]), len(CFG["splits"])), np.nan)
        for bi, B in enumerate(CFG["budgets"]):
            if T == 1.0:
                Nr = hybrid_M_for_budget(null_cod, B, pricing)
                mse_r = hybrid_mse_at_M(null_cod, Nr) if Nr >= 1 else np.nan
            else:   # baseline is always the T=1-drawn cache
                mse_r = float(rskd_t1cache_mse(T, [B], pricing)["best"][0])
            for si, rho in enumerate(CFG["splits"]):
                # rho = 0 is exactly RSKD; rho > 0 FORCES a nonzero codec so
                # the cell shows true forced-split performance, losses included
                cand = ([null_cod] if rho == 0 else
                        [c for c in cods if c["family"] in ("lowrank", "topk")
                         and 0 < c["bytes_code"] <= rho * B + 1e-9])
                best = np.inf
                for c in cand:
                    M = hybrid_M_for_budget(c, B, pricing)
                    if M >= 1.0:
                        best = min(best, hybrid_mse_at_M(c, M))
                if np.isfinite(best) and np.isfinite(mse_r):
                    grid[bi, si] = best / mse_r
        store[T] = grid
    log(f"sweep T={T:g} done; win-map row B=16 (coder pricing): "
        + np.array2string(RES["win"][T][list(CFG["budgets"]).index(16.0)]
                          if 16.0 in CFG["budgets"] else RES["win"][T][0],
                          precision=2))

# win-condition panel + mechanism notes (proposal ablation, mult diagnostics)
def pick_best(family, T, B, pricing="real"):
    best, bv = None, np.inf
    for c in CODECS:
        if c["family"] == family and c["T"] == T:
            M = hybrid_M_for_budget(c, B, pricing)
            if M >= 1.0:
                v = hybrid_mse_at_M(c, M)
                if v < bv:
                    best, bv = c, v
    return best


B0 = CFG["mc_budget"]
_entries, _notes = [], []
for T in CFG["temps"]:
    nullc = next(c for c in CODECS if c["family"] == "null" and c["T"] == T)
    if T == 1.0:
        Nr = hybrid_M_for_budget(nullc, B0, "coder")
        rskd_arr = hybrid_mse_arr(nullc, Nr)
        base_tag = f"N={Nr:.1f}"
    else:   # T=1-drawn cache: per-position array of the better variant
        b1, bT = BASE[1.0], BASE[T]
        bits1 = float(b1["Ep_bits_coder"].mean())
        N_re = B0 * 8.0 / bits1
        arr_re = bT["cross_l2"] + (1.0 - b1["p_l2sq"]) / N_re
        N_is = B0 * 8.0 / (bits1 + CFG["weight_bits"])
        arr_is = (bT["chi2_t1"] - bT["p_l2sq"]) / N_is
        if arr_re.mean() < arr_is.mean():
            rskd_arr, base_tag = arr_re, f"T1-reuse N={N_re:.1f}"
        else:
            rskd_arr, base_tag = arr_is, f"T1+IS N={N_is:.1f}"
    for fam, col in [("lowrank", C["hyb_lr"]), ("topk", C["hyb_tk"])]:
        c = pick_best(fam, T, B0, "coder")
        if c is None:
            continue
        M = hybrid_M_for_budget(c, B0, "coder")
        ratio = hybrid_mse_arr(c, M) / np.clip(rskd_arr, 1e-15, None)
        _entries.append(dict(label=f"{c['name']} (M={M:.1f} vs {base_tag})",
                             ratio=ratio, color=col, T=T))
for c in CODECS:
    if c["family"] == "lowrank" and c["param"] == min(CFG["d_list"]):
        ess = 1.0 / np.clip(c["chi2"], 1.0, None)
        heavy = float((c["chi2_max"] > 0.5 * c["chi2"]).mean())
        _notes.append(f"mult IS {c['name']}: median ESS/M {np.median(ess):.3f}, "
                      f"{100*heavy:.0f}% pos heavy-tailed")
for T in CFG["temps"]:
    c = pick_best("lowrank", T, B0, "coder")
    if c is not None:
        v_opt = np.median(c["l1"] ** 2 - c["l2sq"])
        v_p = np.median(c["rsq_over_p"] - c["l2sq"])
        v_def = np.median(c["var_def"])
        _notes.append(f"proposal T={T:g} {c['name']} (median var*M): s~|r| "
                      f"{v_opt:.3f} | s~p {v_p:.3f} | defensive {v_def:.3f}")
RES["wincond"] = dict(entries=_entries, note="\n".join(_notes))

# last-layer analytic f-spread ratio at every position (best codec at B0, T=1)
_c0 = pick_best("lowrank", 1.0, B0, "coder") or next(
    c for c in CODECS if c["family"] == "lowrank" and c["T"] == 1.0)
_b = BASE[1.0]
_num = (_b["normq2"] + 1.0) - 2.0 * _c0["absr_q"] / np.clip(_c0["l1"], 1e-12, None)
_den = (_b["normq2"] + 1.0) - 2.0 * _b["p_q"]
RES["fspread"] = dict(lastlayer_ratio=np.clip(_num, 1e-9, None)
                      / np.clip(_den, 1e-9, None), fullnet=[])
save_plots(force=True)

# ============================== stage 4: logit-space Monte-Carlo validation
def build_rows(cod, Zt, Zq):
    T = cod["T"]
    fn = builder_fn(cod)
    ps, phs = [], []
    for i in range(0, Zt.shape[0], CH):
        p = F.softmax(Zt[i:i + CH] / T, dim=-1)
        ps.append(p)
        phs.append(fn(Zt[i:i + CH], p, T))
    return torch.cat(ps), torch.cat(phs)


def make_sampler(p_rows, ph_rows, kind, M, scalarfree=False):
    if kind == "hybrid":
        r = p_rows - ph_rows
        ar = r.abs()
        l1 = ar.sum(1, keepdim=True)
        s = ar + 1e-20

        def draw():
            ys = torch.multinomial(s, M, replacement=True)
            sg = torch.sign(r.gather(1, ys))
            qh = l1 if scalarfree else \
                DELTA * torch.floor(l1 / DELTA + torch.rand_like(l1))
            tgt = ph_rows.clone()
            tgt.scatter_add_(1, ys, (qh * sg / M).to(tgt.dtype))
            return tgt
        return draw
    if kind == "mult":
        shat = ph_rows / ph_rows.sum(1, keepdim=True).clamp_min(1e-38)

        def draw():
            ys = torch.multinomial(shat, M, replacement=True)
            w = p_rows.gather(1, ys) / shat.gather(1, ys).clamp_min(1e-38)
            tgt = torch.zeros_like(p_rows)
            tgt.scatter_add_(1, ys, w / M)
            return tgt
        return draw
    raise ValueError(kind)


LMC = []   # (label, codec, kind, M, color)
for T in CFG["temps"]:
    nullc = next(c for c in CODECS if c["family"] == "null" and c["T"] == T)
    if T == 1.0:
        LMC.append((f"rskd_T{T:g}", nullc, "hybrid",
                    max(1, int(hybrid_M_for_budget(nullc, B0, "coder"))),
                    C["rskd"]))
    else:   # baseline cache drawn at T=1, IS-corrected to T (stored weights)
        bits1 = float(BASE[1.0]["Ep_bits_coder"].mean())
        LMC.append((f"rskd-t1c_T{T:g}", nullc, "t1cache",
                    max(1, int(B0 * 8.0 / (bits1 + CFG["weight_bits"]))),
                    C["rskd"]))
    for fam, col in [("lowrank", C["hyb_lr"]), ("topk", C["hyb_tk"])]:
        c = pick_best(fam, T, B0, "coder")
        if c is not None:
            LMC.append((f"hyb-{c['name']}", c, "hybrid",
                        max(1, int(hybrid_M_for_budget(c, B0, "coder"))), col))
    if T == 1.0:
        cu = next(c for c in CODECS if c["family"] == "unig" and c["T"] == T)
        LMC.append((f"hyb-{cu['name']}", cu, "hybrid",
                    max(1, int(hybrid_M_for_budget(nullc, B0, "coder"))),
                    C["ink2"]))
    cm = next((c for c in CODECS if c["family"] == "lowrank" and c["T"] == T
               and c["param"] == min(CFG["d_list"])), None)
    if cm is not None:
        Mm = max(1, int((B0 - cm["bytes_code"]) * 8.0
                        / (cm["idbits_shat_coder_mean"] + CFG["weight_bits"])))
        LMC.append((f"mult-{cm['name']}", cm, "mult", Mm, C["mult"]))

sub_np = np.sort(RNG.choice(NE, size=min(CFG["logitmc_pos"], NE), replace=False))
sub = torch.tensor(sub_np, device=DEV)
RES["varlaw"] = dict(configs=[], lastlayer=[])
for li, (label, cod, kind, M, col) in enumerate(LMC):
    if kind == "t1cache":
        p_rows = F.softmax(Zt_ev[sub] / cod["T"], dim=-1)
        ph_rows = F.softmax(Zt_ev[sub], dim=-1)   # proposal = p_1
        draw = make_sampler(p_rows, ph_rows, "mult", M)
    else:
        p_rows, ph_rows = build_rows(cod, Zt_ev[sub], Zq_ev[sub])
        draw = make_sampler(p_rows, ph_rows, kind, M,
                            scalarfree=cod["scalarfree"])
    J = CFG["logitmc_reps"]
    s_mse = torch.zeros(p_rows.shape[0], device=DEV)
    s_mean = torch.zeros_like(p_rows)
    for j in range(J):
        t = draw()
        s_mse += ((t - p_rows) ** 2).sum(1)
        s_mean += t
        if j % 32 == 0:
            save_plots()
    emp = s_mse / J
    bias2 = ((s_mean / J - p_rows) ** 2).sum(1)
    zratio = float(bias2.sum() / (emp.sum() / J))   # ~1 if unbiased
    if kind == "hybrid":
        ana_per = hybrid_mse_arr(cod, M)[sub_np]
    elif kind == "t1cache":
        ana_per = (BASE[cod["T"]]["chi2_t1"]
                   - BASE[cod["T"]]["p_l2sq"])[sub_np] / M
    else:
        ana_per = (cod["chi2"] - BASE[cod["T"]]["p_l2sq"])[sub_np] / M
    ana = float(np.clip(ana_per, 1e-15, None).mean())
    RES["varlaw"]["configs"].append(dict(
        label=label, analytic=ana, empirical=float(emp.mean()),
        bias_z=zratio, color=col, M=M))
    if li == 1:
        RES["varlaw"]["perpos"] = (np.clip(ana_per, 1e-12, None),
                                   emp.cpu().numpy())
    log(f"logit-MC {label} (M={M}): analytic {ana:.3e} empirical "
        f"{float(emp.mean()):.3e} bias_z {zratio:.2f} (~1 if unbiased)")
    del p_rows, ph_rows
    if DEV == "cuda":
        torch.cuda.empty_cache()
save_plots(force=True)

# ========================== stage 5: full-parameter-space Monte-Carlo check
pos_mc = torch.tensor([(s, t) for s in range(CFG["n_seq_mc"])
                       for t in range(CFG["min_pos"], L - 1)],
                      dtype=torch.long, device=DEV)
Zt_mc, _ = gather_rows(teacher, seq_mc, pos_mc)
Zq_mc, H2_mc = gather_rows(student, seq_mc, pos_mc, hidden=True)
P_MC = Zt_mc.shape[0]
mc_ids = seq_mc.to(DEV)
params = list(student.parameters())
OUT_W = student.get_output_embeddings().weight


_LP_CACHE = {}   # the loss is linear in log-probs and the input batch is
                 # fixed, so one retained-graph forward per T serves every
                 # replicate; gradients are bit-identical to per-call forwards


def kd_backward(tgt_rows, T):
    student.zero_grad(set_to_none=True)
    if T not in _LP_CACHE:
        lg = student(mc_ids, use_cache=False).logits[..., :VOCAB].float()
        lp = F.log_softmax(lg / T, dim=-1)[:, CFG["min_pos"]:L - 1, :]
        _LP_CACHE[T] = lp.reshape(P_MC, VOCAB)
    loss = -(tgt_rows * _LP_CACHE[T]).sum() / P_MC
    loss.backward(retain_graph=True)
    g = torch.cat([p.grad.reshape(-1) for p in params])
    gll = OUT_W.grad.reshape(-1).clone()
    return g, gll


MCC = [("rskd_T1", "rskd", 1.0), ("hyb-lr_T1", "hyb_lr", 1.0),
       ("hyb-tk_T1", "hyb_tk", 1.0), ("mult_T1", "mult", 1.0),
       ("map_T1", "map", 1.0), ("topk-tgt_T1", "tkt", 1.0),
       ("rskd-t1c_T2", "rskd", 2.0), ("hyb-lr_T2", "hyb_lr", 2.0)]
RES["parammc"] = {}
G_ref, Gll_ref = {}, {}
with torch.enable_grad():
    for T in CFG["temps"]:
        g, gll = kd_backward(F.softmax(Zt_mc / T, dim=-1), T)
        G_ref[T], Gll_ref[T] = g.clone(), gll.clone()
    log(f"exact G computed: ||G||={float(G_ref[1.0].norm()):.4e} "
        f"({len(G_ref[1.0])/1e6:.0f}M params)")

    for label, kindkey, T in MCC:
        nullc = next(c for c in CODECS if c["family"] == "null" and c["T"] == T)
        det = kindkey in ("map", "tkt")
        kind, M = "hybrid", 0
        if kindkey == "rskd":
            cod = nullc
            if T == 1.0:
                M = max(1, int(hybrid_M_for_budget(nullc, B0, "coder")))
            else:   # T=1-drawn cache + stored IS weights (the real incumbent)
                kind = "t1cache"
                bits1 = float(BASE[1.0]["Ep_bits_coder"].mean())
                M = max(1, int(B0 * 8.0 / (bits1 + CFG["weight_bits"])))
        elif kindkey in ("hyb_lr", "hyb_tk"):
            cod = pick_best("lowrank" if kindkey == "hyb_lr" else "topk",
                            T, B0, "coder")
            if cod is None:
                continue
            M = max(1, int(hybrid_M_for_budget(cod, B0, "coder")))
        elif kindkey == "mult":
            cod = next(c for c in CODECS if c["family"] == "lowrank"
                       and c["T"] == T and c["param"] == min(CFG["d_list"]))
            kind = "mult"
            M = max(1, int((B0 - cod["bytes_code"]) * 8.0
                           / (cod["idbits_shat_coder_mean"] + CFG["weight_bits"])))
        elif kindkey == "map":
            cands = [c for c in CODECS if c["family"] == "lowrank" and c["T"] == T
                     and c["bytes_code"] <= B0 + 1e-9]
            cod = min(cands, key=lambda c: float(c["l2sq"].mean()))
        else:   # top-k renormalized target
            cands = [c for c in CODECS if c["family"] == "topk" and c["T"] == T
                     and c["bytes_code"] <= B0 + 1e-9]
            if not cands:
                continue
            cod = max(cands, key=lambda c: c["param"])
        if kind == "t1cache":
            p_rows = F.softmax(Zt_mc / T, dim=-1)
            ph_rows = F.softmax(Zt_mc, dim=-1)   # proposal = p_1
        else:
            p_rows, ph_rows = build_rows(cod, Zt_mc, Zq_mc)
        G, Gll = G_ref[T], Gll_ref[T]
        if det:
            if kindkey == "map":
                tgt = ph_rows
            else:
                vals, ix = p_rows.topk(cod["param"], dim=1)
                tgt = torch.zeros_like(p_rows).scatter_(
                    1, ix, vals / vals.sum(1, keepdim=True))
            g, gll = kd_backward(tgt, T)
            e = dict(rel_rmse=float((g - G).norm() / G.norm()),
                     rel_bias=float((g - G).norm() / G.norm()), bias_floor=0.0,
                     cos=float(F.cosine_similarity(g, G, dim=0)), J=1, M=0,
                     codec=cod["name"], stochastic=False,
                     ll_mse=float((gll - Gll).norm() ** 2))
        else:
            draw = make_sampler(p_rows, ph_rows,
                                "mult" if kind == "t1cache" else kind, M,
                                scalarfree=cod["scalarfree"])
            J = CFG["mc_reps"]
            sum_g = torch.zeros_like(G)
            s_gg = s_mse = s_ll = 0.0
            for j in range(J):
                g, gll = kd_backward(draw(), T)
                sum_g += g
                s_gg += float(g.norm() ** 2)
                s_mse += float((g - G).norm() ** 2)
                s_ll += float((gll - Gll).norm() ** 2)
                save_plots()
            gbar = sum_g / J
            tr_var = max(s_gg / J - float(gbar.norm() ** 2), 1e-30) * J / (J - 1)
            bias2 = float((gbar - G).norm() ** 2)
            e = dict(rel_rmse=math.sqrt(s_mse / J) / float(G.norm()),
                     rel_bias=math.sqrt(bias2) / float(G.norm()),
                     bias_floor=math.sqrt(tr_var / J) / float(G.norm()),
                     bias_ratio=bias2 / (tr_var / J),
                     cos=float(F.cosine_similarity(gbar, G, dim=0)),
                     J=J, M=M, codec=cod["name"], stochastic=True,
                     ll_mse=s_ll / J)
            del sum_g
        RES["parammc"][label] = e
        log(f"param-MC {label} ({cod['name']}, M={e['M']}): relRMSE "
            f"{e['rel_rmse']:.4f} relbias {e['rel_bias']:.4f} floor "
            f"{e['bias_floor']:.4f} cos {e['cos']:.4f}")
        del p_rows, ph_rows
        if DEV == "cuda":
            torch.cuda.empty_cache()
        save_plots(force=True)

# analytic last-layer Gram MSE (claim C8) vs measured last-layer MC MSE, T=1.
# Only stochastic (unbiased) configs: cross-position bias terms would not
# cancel for deterministic arms, so those need full covariance, not scalars.
try:
    if TIED:
        log("last-layer Gram check skipped: student ties embeddings")
        raise StopIteration
    h2_mc = H2_mc.cpu().numpy().astype(np.float64)
    p1 = F.softmax(Zt_mc, dim=-1)
    q1 = F.softmax(Zq_mc, dim=-1)
    base_mc = dict(normq2=(q1 * q1).sum(1).cpu().numpy().astype(np.float64),
                   p_q=(p1 * q1).sum(1).cpu().numpy().astype(np.float64))
    del p1, q1
    for label in ("rskd_T1", "hyb-lr_T1", "hyb-tk_T1"):
        if label not in RES["parammc"]:
            continue
        e = RES["parammc"][label]
        cod = next(c for c in CODECS if c["name"] == e["codec"])
        sc = codec_scalars(builder_fn(cod), 1.0, Zt=Zt_mc, Zq=Zq_mc)
        l1, l2 = sc["l1"], sc["l2sq"]
        nq = base_mc["normq2"]
        rKr = nq * sc["sumr"] ** 2 - 2 * sc["sumr"] * sc["r_q"] + l2
        diag = l1 * ((nq + 1.0) * l1 - 2.0 * sc["absr_q"])
        per = h2_mc * np.clip(diag - rKr, 0, None) / max(e["M"], 1)
        # loss averages over P positions and per-position noise is independent,
        # so Var[(1/P) sum_i eps_i] = mean(per)/P
        ana = float(per.mean()) / P_MC
        RES["varlaw"]["lastlayer"].append(dict(
            label=label, analytic=max(ana, 1e-30), empirical=e["ll_mse"],
            color=dict(rskd_T1=C["rskd"]).get(
                label, C["hyb_lr"] if "lr" in label else C["hyb_tk"])))
        log(f"last-layer Gram {label}: analytic {ana:.3e} vs MC {e['ll_mse']:.3e}")
except StopIteration:
    pass
except Exception:
    traceback.print_exc()
save_plots(force=True)

_LP_CACHE.clear()   # release the retained stage-5 graphs
student.zero_grad(set_to_none=True)
if DEV == "cuda":
    torch.cuda.empty_cache()


# ================================ stage 6: full-network f-spread measurement
def measure_fspread(model, tag, color, y_offset):
    """Unbiased E_s||f||^2 / E_p||f||^2 via ids drawn FROM s and FROM p
    (critique fix: no top-k coverage bias), positions stratified by entropy."""
    fn = builder_fn(_c0)
    pe = pos_ev.cpu().numpy()
    cand = [i for i in range(NE) if 64 <= pe[i][1] <= min(255, L - 2)]
    cand.sort(key=lambda i: BASE[1.0]["Ep_bits"][i])
    picks = [cand[i] for i in
             np.linspace(0, len(cand) - 1, CFG["fspread_pos"]).astype(int)]
    ratios = []
    for row_i in picks:
        s_id, t = int(pe[row_i][0]), int(pe[row_i][1])
        z = Zt_ev[row_i:row_i + 1]
        p = F.softmax(z, dim=-1)
        r = (p - fn(z, p, 1.0))[0]
        nd = CFG["fspread_draws"]
        ys_s = torch.multinomial(r.abs() + 1e-20, nd, replacement=True)
        ys_p = torch.multinomial(p[0], nd, replacement=True)
        uniq = torch.unique(torch.cat([ys_s, ys_p]))
        prefix = seq_ev[s_id, :t + 1].to(DEV)[None]
        with torch.enable_grad():
            lp = F.log_softmax(
                model(prefix, use_cache=False).logits[0, -1, :VOCAB].float(),
                dim=-1)
            n2 = {}
            for y in uniq.tolist():
                gs = torch.autograd.grad(-lp[y], list(model.parameters()),
                                         retain_graph=True)
                n2[y] = float(sum((gg * gg).sum() for gg in gs))
            del lp
        model.zero_grad(set_to_none=True)
        es = float(np.mean([n2[int(y)] for y in ys_s]))
        ep = float(np.mean([n2[int(y)] for y in ys_p]))
        ratios.append(es / max(ep, 1e-30))
        save_plots()
    RES["fspread"]["fullnet"].append(dict(
        label=f"full net, {tag}", ratios=np.array(ratios), color=color,
        y=y_offset))
    log(f"f-spread {tag}: " + np.array2string(np.array(ratios), precision=2))


measure_fspread(student, "student late", C["hyb_lr"], 3.0)
if CFG["student_rev_early"]:
    try:
        student_early = load_lm(CFG["student"], torch.float32,
                                revision=CFG["student_rev_early"])
        measure_fspread(student_early,
                        f"student early ({CFG['student_rev_early']})",
                        C["tkt"], 6.0)
        del student_early
        if DEV == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        log(f"early-checkpoint f-spread skipped: {type(e).__name__}: {e}")
else:
    log("early-checkpoint f-spread skipped (student_rev_early=None; the "
        "Pythia pair provides step branches if you want this probe)")
save_plots(force=True)

# ========================================= stage 7: verdicts + json dump
verdicts = {}
stoch = {k: v for k, v in RES["parammc"].items() if v.get("stochastic")}
if stoch:
    worst = max(v.get("bias_ratio", 0.0) for v in stoch.values())
    verdicts["bias_gate"] = dict(
        worst_bias_ratio=worst, passed=bool(worst < 3.0),
        note="||gbar-G||^2/(trVar/J) in full param space; ~1 if unbiased. "
        "Detection floor per config = bias_floor in panel 5.")
vl = RES["varlaw"]["configs"]
if vl:
    rel = {v["label"]: abs(math.log(v["empirical"] / v["analytic"]))
           for v in vl}
    nonmult = [v for k, v in rel.items()
               if not (k.startswith("mult") or "t1c" in k)]
    verdicts["variance_law"] = dict(
        max_abs_log_ratio_additive=max(nonmult), per_config=rel,
        passed=bool(max(nonmult) < 0.1),
        note="IS arms (mult, t1cache) excluded from the gate: chi2 MC "
        "underestimates on heavy-tailed positions; closed form rules there.")
fs = RES["fspread"]
med_ll = float(np.median(fs["lastlayer_ratio"]))
fn_all = (np.concatenate([e["ratios"] for e in fs["fullnet"]])
          if fs["fullnet"] else np.array([np.nan]))
verdicts["f_spread"] = dict(
    lastlayer_median=med_ll, fullnet_median=float(np.nanmedian(fn_all)),
    threshold_shrink_on_l1=1.0 / math.sqrt(max(float(np.nanmedian(fn_all)), 1e-9)))
win_tbl = {}
for pricing, store in [("coder", RES["win"]), ("unigram", RES["win_unigram"]),
                       ("oracle", RES["win_oracle"])]:
    win_tbl[pricing] = {}
    for T in CFG["temps"]:
        g = store[T]
        win_tbl[pricing][f"T{T:g}"] = {
            f"B{int(b)}": (float(np.nanmin(g[i])) if np.isfinite(g[i]).any()
                           else None)
            for i, b in enumerate(CFG["budgets"])}
verdicts["best_hybrid_over_rskd_var_ratio"] = win_tbl
verdicts["bias_corr_index"] = {c["name"]: c["bias_corr"] for c in CODECS
                               if c["family"] in ("lowrank", "topk")}
RES["verdicts"] = verdicts

print("\n" + "=" * 76)
print("VERDICTS (go/no-go gate)")
print("=" * 76)
bg = verdicts.get("bias_gate", {})
print(f"[1] bias gate:     {'PASS' if bg.get('passed') else 'FAIL/NA'}   "
      f"worst full-param bias_ratio={bg.get('worst_bias_ratio', float('nan')):.2f} "
      "(~1 = statistically zero)")
vlv = verdicts.get("variance_law", {})
print(f"[2] variance law:  {'PASS' if vlv.get('passed') else 'FAIL/NA'}   "
      f"max |log emp/ana| (additive arms) = "
      f"{vlv.get('max_abs_log_ratio_additive', float('nan')):.3f}")
print(f"[3] f-spread:      full-net median {verdicts['f_spread']['fullnet_median']:.2f} "
      f"(last-layer {med_ll:.2f}); win threshold on ||r||_1 shrinks by "
      f"{verdicts['f_spread']['threshold_shrink_on_l1']:.2f}x")
print("[4] matched-byte best hybrid/RSKD MSE ratio (<1 = hybrid wins; "
      "T!=1 baseline = T1-drawn cache, best of reuse/IS):")
for pricing in ("coder", "unigram", "oracle"):
    for tkey, row in win_tbl[pricing].items():
        print(f"      [{pricing:6s}] {tkey}: "
              + "  ".join(f"{k}={v:.3g}" if v is not None else f"{k}=n/a"
                          for k, v in row.items()))
print("[5] deterministic-map correlated-bias index (1 = fully systematic):")
print("      " + "  ".join(f"{k}:{v:.2f}" for k, v in
                           list(verdicts["bias_corr_index"].items())[:8]))
print("=" * 76)


def _tojson(o):
    if isinstance(o, dict):
        return {k: _tojson(v) for k, v in o.items()
                if k != "phat_builder" and not isinstance(v, np.ndarray)
                and not torch.is_tensor(v)}
    if isinstance(o, (list, tuple)):
        return [_tojson(x) for x in o]
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return o


with open(CFG["json_path"], "w") as fh:
    json.dump(_tojson(dict(
        cfg=dict(CFG), verdicts=verdicts, parammc=RES["parammc"],
        varlaw_configs=RES["varlaw"]["configs"],
        varlaw_lastlayer=RES["varlaw"]["lastlayer"],
        pricing=RES["pricing"],
        resid=[{k: c.get(k) for k in
                ("name", "family", "T", "param", "bytes_code", "l1_mean",
                 "l1_train_mean", "idbits_real_mean", "idbits_coder_mean",
                 "idbits_oracle_mean", "best_lam", "best_lam_coder",
                 "bias_corr")} for c in CODECS])),
        fh, indent=1, default=str)
save_plots(force=True)
log(f"DONE in {(time.time()-_T0)/60:.1f} min — see {CFG['plot_path']} and "
    f"{CFG['json_path']}")
