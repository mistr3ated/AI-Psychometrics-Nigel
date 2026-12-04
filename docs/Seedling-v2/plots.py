# Seedling — figures of the training run
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: AI for Psychological Measurement. https://psychometrics.ai.
#
#     python plots.py                  # reads run/, writes figures/
#     python plots.py --compare 4.6394 # adds a reference line for an earlier model's validation loss

import argparse
import glob
import json
import math
import os
import textwrap

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8984"
GRID, SURFACE = "#e6e5e1", "#ffffff"
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
HEAT = LinearSegmentedColormap.from_list("seedling", ["#ffffff", "#cde2fb", "#86b6ef", "#2a78d6", "#104281", "#0d366b"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.labelsize": 11, "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
    "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 10, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def smooth(y, alpha=0.02):
    out, s = [], y[0]
    for v in y:
        s = alpha * v + (1 - alpha) * s
        out.append(s)
    return np.array(out)


def tokens_axis(ax, max_tokens):
    unit, div = ("billions", 1e9) if max_tokens >= 1e9 else ("millions", 1e6)
    ax.set_xlabel(f"Training tokens seen ({unit})")
    return div


def subtitle(ax, text):
    ax.text(0, 1.01, text, transform=ax.transAxes, color=INK_2, fontsize=10, va="bottom")


def pick_checks(evals, n=6):
    """Step 0, then checks spread roughly evenly on a log scale up to the last one."""
    if len(evals) <= n:
        return evals
    steps = np.array([e["step"] for e in evals])
    wanted = [0] + list(np.geomspace(max(steps[1], 1), steps[-1], n - 1))
    idx = sorted({int(np.abs(steps - w).argmin()) for w in wanted})
    return [evals[i] for i in idx]


def ramp(n):
    return [RAMP[int(round(i))] for i in np.linspace(1, len(RAMP) - 1, n)]


def fig_loss(m, ev, info, out, compare=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    div = tokens_axis(ax, m[-1]["tokens"])
    t = np.array([r["tokens"] for r in m]) / div
    y = np.array([r["train_loss"] for r in m])
    ax.plot(t, y, color=BLUE, alpha=0.18, lw=1)
    ax.plot(t, smooth(y), color=BLUE, lw=2, label="Training (smoothed)")
    vt = np.array([e["tokens"] for e in ev]) / div
    vy = np.array([e["val_loss"] for e in ev])
    ax.plot(vt, vy, color=ORANGE, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5, label="Validation")
    chance = math.log(info["vocab"])
    ax.axhline(chance, color=INK_3, lw=1, ls="--")
    ax.text(t[-1], chance, f"Random guessing: ln {info['vocab']:,} = {chance:.2f}", color=INK_2,
            fontsize=9, ha="right", va="bottom")
    if compare:
        ax.axhline(compare, color=INK_3, lw=1, ls=":")
        ax.text(t[-1], compare, f"Earlier model: {compare:.2f}", color=INK_2, fontsize=9, ha="right", va="bottom")
    best = ev[int(np.argmin(vy))]
    ax.annotate(f"{best['val_loss']:.2f} (perplexity {math.exp(best['val_loss']):.0f})",
                (best["tokens"] / div, best["val_loss"]), xytext=(-8, 12), textcoords="offset points",
                ha="right", color=INK, fontsize=10)
    ax.set_ylabel("Cross-entropy loss")
    low = min(vy.min(), y.min(), compare or 99)
    ax.set_ylim(max(0, low - 0.5), chance + 0.6)
    ax.set_xlim(0, t[-1] * 1.01)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.88))
    ax.set_title("Loss during training")
    fig.savefig(os.path.join(out, "loss.png"))
    plt.close(fig)


def fig_learning_rate(m, info, out):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    div = tokens_axis(ax, m[-1]["tokens"])
    t = np.array([r["tokens"] for r in m]) / div
    lr = np.array([r["lr"] for r in m])
    ax.plot(t, lr, color=BLUE, lw=2)
    warm = info["train_config"]["warmup_steps"]
    if warm < len(t):
        ax.annotate("linear warm-up", (t[warm - 1], lr[warm - 1]), xytext=(8, -26), textcoords="offset points",
                    color=INK_2, fontsize=9)
    ax.text(t[len(t) // 2], lr[len(t) // 2], "  cosine decay", color=INK_2, fontsize=9, va="bottom")
    ax.set_ylabel("Learning rate")
    ax.set_ylim(0, lr.max() * 1.15)
    ax.set_xlim(0, t[-1] * 1.01)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_title("Learning rate schedule")
    fig.savefig(os.path.join(out, "learning_rate.png"))
    plt.close(fig)


def fig_grad_norm(m, info, out):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    div = tokens_axis(ax, m[-1]["tokens"])
    t = np.array([r["tokens"] for r in m]) / div
    g = np.array([r["grad_norm"] for r in m])
    ax.plot(t, g, color=BLUE, alpha=0.18, lw=1)
    ax.plot(t, smooth(g), color=BLUE, lw=2)
    clip = info["train_config"]["grad_clip"]
    ax.axhline(clip, color=INK_3, lw=1, ls="--")
    ax.text(t[-1], clip, "clipping threshold", color=INK_2, fontsize=9, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylabel("Gradient norm (before clipping)")
    ax.set_xlim(0, t[-1] * 1.01)
    ax.set_title("Size of the gradient at each step")
    fig.savefig(os.path.join(out, "gradient_norm.png"))
    plt.close(fig)


def fig_position_loss(ev, out):
    checks = [e for e in pick_checks(ev) if e["step"] > 0]
    T = len(checks[0]["pos_loss"])
    edges = np.unique(np.geomspace(1, T + 1, 25).astype(int))
    centres = np.sqrt(edges[:-1] * edges[1:])
    fig, ax = plt.subplots(figsize=(9, 5))
    for e, c in zip(checks, ramp(len(checks))):
        y = np.array(e["pos_loss"])
        binned = [y[a - 1:b - 1].mean() for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(centres, binned, color=c, lw=2, marker="o", ms=4, mec=SURFACE, mew=1, label=f"step {e['step']:,}")
        ax.text(centres[-1] * 1.08, binned[-1], f"step {e['step']:,}", color=INK_2, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.9, T * 1.9)
    ax.set_xlabel("Position of the predicted token in the 1,024-token context (log scale)")
    ax.set_ylabel("Validation loss")
    ax.legend(loc="lower left", ncols=3)
    ax.set_title("Validation loss by position in the context")
    fig.savefig(os.path.join(out, "loss_by_position.png"))
    plt.close(fig)


def fig_update_ratio(ev, out):
    ev = [e for e in ev if any("update_ratio" in v for v in e["layers"].values())]
    if not ev:
        return
    names = list(ev[0]["layers"].keys())
    fig, ax = plt.subplots(figsize=(9, 5))
    div = tokens_axis(ax, ev[-1]["tokens"])
    t = np.array([e["tokens"] for e in ev]) / div
    for name, c in zip(names, ramp(len(names))):
        ax.plot(t, [e["layers"][name]["update_ratio"] for e in ev], color=c, lw=2, label=name)
    ax.set_yscale("log")
    ax.set_ylabel("Size of one update ÷ size of the weights")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), ncols=1)
    ax.set_title("How much each layer changes in one step")
    fig.savefig(os.path.join(out, "update_size.png"))
    plt.close(fig)


def fig_throughput(m, info, out):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    hours = np.array([r["elapsed_s"] for r in m]) / 3600
    tps = np.array([r["tokens_per_s"] for r in m])
    ax.plot(hours, tps, color=BLUE, alpha=0.18, lw=1)
    ax.plot(hours, smooth(tps), color=BLUE, lw=2)
    ax.set_xlabel("Hours")
    ax.set_ylabel("Tokens per second")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(0, tps.max() * 1.15)
    ax.set_title(f"Training speed on {info['device']}")
    fig.savefig(os.path.join(out, "speed.png"))
    plt.close(fig)


def fig_attention(run_dir, out):
    files = sorted(glob.glob(os.path.join(run_dir, "attention", "step_*.npz")))
    if len(files) < 2:
        return
    first = next((f for f in files if not f.endswith("step_000000.npz")), files[0])
    shown = [("Early in training", first), ("End of training", files[-1])]
    n_layer, n_head = np.load(files[-1])["weights"].shape[:2]
    layers = sorted({0, n_layer // 2 - 1, n_layer - 1})
    fig, axes = plt.subplots(len(shown), len(layers), figsize=(4.2 * len(layers), 4.3 * len(shown)))
    for r, (label, f) in enumerate(shown):
        d = np.load(f)
        tokens = [t.strip() or "␣" for t in d["tokens"]]
        step = int(os.path.basename(f)[5:11])
        for c, layer in enumerate(layers):
            ax = axes[r, c]
            w = d["weights"][layer].mean(0)    # average over heads
            ax.imshow(w, cmap=HEAT, vmin=0, vmax=1)
            ax.grid(False)
            ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=8)
            ax.set_yticks(range(len(tokens)), tokens, fontsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"Layer {layer + 1}, step {step:,}", fontsize=11, loc="left")
            if c == 0:
                ax.set_ylabel(f"{label}\n\nAttending token", color=INK)
            if r == len(shown) - 1:
                ax.set_xlabel("Attended-to token")
    fig.suptitle(f"Attention weights for one sentence (average of {n_head} heads)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "attention.png"))
    plt.close(fig)


def fig_samples(ev, out):
    prompt = list(ev[0]["samples"].keys())[0]
    blocks = []
    for e in pick_checks(ev):
        text = " ".join(e["samples"][prompt].replace("\ufffd", "").split())   # drop broken byte characters
        blocks.append((f"Step {e['step']:,}  ·  loss {e['val_loss']:.2f}", textwrap.wrap(prompt + " " + text, 90)))
    line_h = 0.24                                   # inches per line of text
    n_lines = sum(1 + len(body) + 0.8 for _, body in blocks)
    fig = plt.figure(figsize=(9, 0.6 + n_lines * line_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    H = fig.get_figheight()
    y = H - 0.15
    ax.text(0.02, y / H, "The same prompt at different points in training", fontsize=13,
            fontweight="bold", va="top", transform=ax.transAxes)
    y -= 0.45
    for head, body in blocks:
        ax.text(0.02, y / H, head, color=INK_2, fontsize=9, va="top", transform=ax.transAxes)
        y -= line_h
        for line in body:
            ax.text(0.02, y / H, line, color=INK, fontsize=10, va="top", transform=ax.transAxes)
            y -= line_h
        y -= 0.8 * line_h
    fig.savefig(os.path.join(out, "samples.png"))
    plt.close(fig)


def short(text, limit=115):
    """Whole sentences up to about `limit` characters, else cut at a word and add an ellipsis."""
    text = " ".join(text.replace("\ufffd", "").split())
    if len(text) <= limit:
        return text
    end = max(text.rfind(c, 0, limit + 1) for c in ".!?")
    return text[:end + 1] if end > 40 else text[:limit].rsplit(" ", 1)[0] + "…"


WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def fig_prompt_tree(run_dir, data_dir, out, prompt="Personality is", seed=1974):
    """One completion of the same prompt from each model kept during training, drawn as a tree."""
    import re
    import torch
    from generation import generate, load_model
    from tokenization import load_tokenizer
    files = sorted(glob.glob(os.path.join(run_dir, "kept", "*.pt")))
    if len(files) < 2 or not os.path.exists(os.path.join(data_dir, "tokenizer", "vocab.json")):
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = load_tokenizer(data_dir)
    branches = []
    for f in files:
        n = int(re.search(r"_(\d+)M_tokens", f).group(1))
        label = "Untrained" if n == 0 else f"{n // 1000}B tokens" if n >= 1000 else f"{n}M tokens"
        branches.append((label, short(generate(load_model(f, device), tok, prompt, 30, 0.8, 0.9, seed))))
    colours = ramp(len(branches))
    fig, ax = plt.subplots(figsize=(11.5, 0.95 * len(branches) + 0.0))
    ax.set_xlim(0, 11); ax.set_ylim(-0.6, len(branches) * 1.05 - 0.45); ax.axis("off")
    rx, ry, bx = 1.05, (len(branches) - 1) * 1.05 / 2, 3.3
    ax.text(rx, ry, prompt + " …", ha="center", va="center", fontsize=12, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.55", fc=INK, ec="none"))
    for i, ((label, text), c) in enumerate(zip(branches, colours)):
        y = (len(branches) - 1 - i) * 1.05
        ax.plot([rx + 0.95, bx - 0.05], [ry, y], color=c, lw=2.2, solid_capstyle="round")
        ax.plot([bx - 0.05], [y], "o", color=c, ms=7, zorder=3)
        ax.text(bx + 0.12, y + 0.2, label, fontsize=10, fontweight="bold", color=INK_2, va="bottom")
        ax.text(bx + 0.12, y + 0.15, "\n".join(textwrap.wrap(text, 98)), fontsize=10.5, color=INK, va="top",
                linespacing=1.12)
    ax.set_title(f"\u201c{prompt} \u2026\u201d at {WORDS.get(len(branches), len(branches))} points in the pre-training of a Large Language Model",
                 loc="left", pad=4)
    ax.text(0, -0.04, f"One sample per stage, seed {seed} throughout; temperature 0.8, top-p 0.9.",
            transform=ax.transAxes, fontsize=9, color=INK_3)
    fig.savefig(os.path.join(out, "prompt_tree.png"))
    plt.close(fig)


def write_text(m, ev, info, out, run_dir):
    best = min(ev, key=lambda e: e["val_loss"])
    hours = m[-1]["elapsed_s"] / 3600
    cost = info["train_config"]["gpu_cost_per_hour"]
    lines = [
        "# Seedling training run", "",
        f"- Parameters: {info['params'] / 1e6:.1f}M ({info['non_embedding_params'] / 1e6:.1f}M excluding embeddings)",
        f"- Training tokens: {m[-1]['tokens']:,} in {m[-1]['step']:,} steps of {info['tokens_per_step']:,}",
        f"- Training data available: {info['train_tokens_available']:,} tokens; epochs: {m[-1]['epoch'] + 1}",
        f"- Hardware: {info['device']}; time: {hours:.2f} h" + (f"; cost: ${hours * cost:.2f}" if cost else ""),
        f"- Best validation loss: {best['val_loss']:.4f} at step {best['step']:,} (perplexity {math.exp(best['val_loss']):.1f})",
        "", "## Samples", "",
    ]
    for e in ev:
        lines.append(f"### Step {e['step']:,} (validation loss {e['val_loss']:.3f})")
        lines.append("")
        for prompt, text in e["samples"].items():
            lines.append(f"- **{prompt}** {' '.join(text.split())}")
        lines.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="run")
    p.add_argument("--out", default="figures")
    p.add_argument("--data-dir", default="data", help="for the tokenizer used by the prompt tree")
    p.add_argument("--compare", type=float, help="validation loss of an earlier model, drawn as a reference line")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    m = read_jsonl(os.path.join(args.run_dir, "metrics.jsonl"))
    ev = read_jsonl(os.path.join(args.run_dir, "evals.jsonl"))
    info = json.load(open(os.path.join(args.run_dir, "run.json")))
    fig_loss(m, ev, info, args.out, args.compare)
    fig_learning_rate(m, info, args.out)
    fig_grad_norm(m, info, args.out)
    fig_throughput(m, info, args.out)
    fig_position_loss(ev, args.out)
    fig_update_ratio(ev, args.out)
    fig_attention(args.run_dir, args.out)
    fig_samples(ev, args.out)
    fig_prompt_tree(args.run_dir, args.data_dir, args.out)
    write_text(m, ev, info, args.out, args.run_dir)
    print(f"figures written to {args.out}/")
