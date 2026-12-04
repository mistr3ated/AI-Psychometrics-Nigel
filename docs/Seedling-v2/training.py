# Seedling — training
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: AI for Psychological Measurement. https://psychometrics.ai.
#
# Each step: forward pass, cross-entropy loss, back propagation, AdamW update (see the
# "How LLMs learn" chapters). Everything needed for the figures is logged to run/:
#   metrics.jsonl    one line per optimiser step (loss, learning rate, gradient norm, speed)
#   evals.jsonl      one line per check (validation loss, loss by position, layer statistics, samples)
#   attention/       attention weights for one sentence at each check
#   latest.pt        checkpoint for resuming; best.pt is the model with the lowest validation loss
#   kept/            the model at fixed token counts during training (step_000039_10M_tokens.pt etc.)
#
#     python training.py                     # full run with the settings in config.py
#     python training.py --resume            # continue after an interruption

import argparse
import dataclasses
import json
import math
import os
import time

import numpy as np
import torch

from config import DataConfig, ModelConfig, TrainConfig
from forward_pass import Seedling
from generation import PROMPTS, generate
from optimization import learning_rate, make_optimizer
from tokenization import load_tokenizer

ATTENTION_SENTENCE = "The psychologist gave the candidate a test, and she passed it easily."


class Blocks:
    """Splits the token stream into non-overlapping windows of seq_len + 1 tokens and serves them
    in a shuffled order. Every window is used once per epoch; a new order is drawn each epoch."""

    def __init__(self, path, seq_len, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.seed = seed
        self.n = (len(self.data) - 1) // seq_len
        self.epoch, self.pos = 0, 0
        self._shuffle()

    def _shuffle(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.order = torch.randperm(self.n, generator=g)

    def next(self, batch_size, device):
        if self.pos + batch_size > self.n:
            self.epoch, self.pos = self.epoch + 1, 0
            self._shuffle()
        idx = self.order[self.pos:self.pos + batch_size].tolist()
        self.pos += batch_size
        return self.batch(idx, device)

    def batch(self, idx, device):
        L = self.seq_len
        rows = np.stack([self.data[i * L:i * L + L + 1] for i in idx]).astype(np.int64)
        xy = torch.from_numpy(rows)
        x, y = xy[:, :-1], xy[:, 1:]          # targets are the inputs shifted by one token
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    def state(self):
        return {"epoch": self.epoch, "pos": self.pos}

    def load_state(self, s):
        self.epoch, self.pos = s["epoch"], s["pos"]
        self._shuffle()


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_for(device):
    """bf16 on recent NVIDIA GPUs, fp16 with loss scaling on older ones (e.g. T4), fp32 elsewhere."""
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype), dtype == torch.float16
    return torch.autocast(device.type, enabled=False), False


def layer_groups(model):
    groups = {"embeddings": [model.E.weight, model.P.weight]}
    for i, b in enumerate(model.blocks):
        groups[f"layer {i + 1}"] = [p for p in b.parameters() if p.dim() >= 2]
    return groups


@torch.no_grad()
def evaluate(model, val, idx_batches, ctx, device):
    """Validation loss, overall and by position in the context window."""
    model.eval()
    total, pos_loss, n = 0.0, None, 0
    for idx in idx_batches:
        x, y = val.batch(idx, device)
        with ctx:
            logits, _ = model(x)
        losses = torch.nn.functional.cross_entropy(
            logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(y.shape)
        total += losses.mean().item()
        pos = losses.mean(0).cpu()
        pos_loss = pos if pos_loss is None else pos_loss + pos
        n += 1
    model.train()
    return total / n, (pos_loss / n).tolist()


@torch.no_grad()
def save_attention(model, tok, device, path):
    model.eval()
    ids = tok.encode(ATTENTION_SENTENCE).ids
    _, _, weights = model(torch.tensor([ids], device=device), return_weights=True)
    np.savez_compressed(path, tokens=np.array([tok.decode([i]) for i in ids]),
                        weights=torch.stack([w[0] for w in weights]).float().cpu().numpy())   # (layer, head, T, T)
    model.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=DataConfig.data_dir)
    p.add_argument("--out-dir", default=TrainConfig.out_dir)
    p.add_argument("--tokens", type=float, default=TrainConfig.max_tokens, help="total training tokens")
    p.add_argument("--micro-batch", type=int, default=TrainConfig.micro_batch)
    p.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum)
    p.add_argument("--warmup", type=int, default=TrainConfig.warmup_steps)
    p.add_argument("--eval-every", type=int, default=TrainConfig.eval_every)
    p.add_argument("--eval-batches", type=int, default=TrainConfig.eval_batches)
    p.add_argument("--gpu-cost", type=float, default=TrainConfig.gpu_cost_per_hour, help="rental price per hour")
    p.add_argument("--keep", default=",".join(f"{t:g}" for t in TrainConfig.keep_at_tokens),
                   help="comma-separated token counts at which to keep a copy of the model")
    p.add_argument("--device")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    mcfg = ModelConfig()
    tcfg = TrainConfig(out_dir=args.out_dir, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                       max_tokens=args.tokens, warmup_steps=args.warmup, eval_every=args.eval_every,
                       eval_batches=args.eval_batches, gpu_cost_per_hour=args.gpu_cost,
                       compile=not args.no_compile,
                       keep_at_tokens=tuple(float(t) for t in args.keep.split(",") if t))
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    device = pick_device(args.device)
    ctx, use_scaler = autocast_for(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.join(tcfg.out_dir, "attention"), exist_ok=True)
    os.makedirs(os.path.join(tcfg.out_dir, "kept"), exist_ok=True)

    tok = load_tokenizer(args.data_dir)
    train = Blocks(os.path.join(args.data_dir, "train.bin"), mcfg.seq_len, tcfg.seed)
    val = Blocks(os.path.join(args.data_dir, "val.bin"), mcfg.seq_len, tcfg.seed)
    # A fixed, evenly spread set of validation windows, so every check uses the same text
    n_val = min(val.n, tcfg.eval_batches * tcfg.micro_batch)
    val_idx = np.linspace(0, val.n - 1, n_val).astype(int).tolist()
    val_batches = [val_idx[i:i + tcfg.micro_batch] for i in range(0, n_val, tcfg.micro_batch)]

    model = Seedling(mcfg).to(device)
    total_params, non_embedding = model.n_params()
    optimizer = make_optimizer(model, tcfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    fwd = torch.compile(model) if tcfg.compile and device.type == "cuda" else model

    step, best_val, elapsed_before = 0, float("inf"), 0.0
    latest = os.path.join(tcfg.out_dir, "latest.pt")
    if args.resume and os.path.exists(latest):
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        train.load_state(ckpt["loader"])
        torch.set_rng_state(ckpt["rng"])
        step, best_val, elapsed_before = ckpt["step"], ckpt["best_val"], ckpt["elapsed"]
        for name in ("metrics.jsonl", "evals.jsonl"):   # drop lines logged after the checkpoint
            path = os.path.join(tcfg.out_dir, name)
            if os.path.exists(path):
                lines = [l for l in open(path) if json.loads(l)["step"] <= step]
                open(path, "w").writelines(lines)
        print(f"resumed at step {step}")

    run_info = {"model_config": dataclasses.asdict(mcfg), "train_config": dataclasses.asdict(tcfg),
                "max_steps": tcfg.max_steps, "tokens_per_step": tcfg.tokens_per_step,
                "params": total_params, "non_embedding_params": non_embedding,
                "train_tokens_available": int(len(train.data)), "val_tokens": int(len(val.data)),
                "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
                "vocab": tok.get_vocab_size()}
    json.dump(run_info, open(os.path.join(tcfg.out_dir, "run.json"), "w"), indent=2)
    print(f"{total_params / 1e6:.1f}M parameters ({non_embedding / 1e6:.1f}M excluding embeddings), "
          f"{tcfg.max_steps:,} steps of {tcfg.tokens_per_step:,} tokens on {run_info['device']}")

    metrics_f = open(os.path.join(tcfg.out_dir, "metrics.jsonl"), "a")
    evals_f = open(os.path.join(tcfg.out_dir, "evals.jsonl"), "a")
    groups = layer_groups(model)

    def check(step, elapsed, update_ratio=None):
        nonlocal best_val
        val_loss, pos_loss = evaluate(fwd, val, val_batches, ctx, device)
        samples = {pr: generate(model, tok, pr, max_new_tokens=40, seed=tcfg.seed) for pr in PROMPTS}
        save_attention(model, tok, device, os.path.join(tcfg.out_dir, "attention", f"step_{step:06d}.npz"))
        layers = {name: {"weight_norm": math.sqrt(sum(p.float().pow(2).sum().item() for p in ps))}
                  for name, ps in groups.items()}
        if update_ratio:
            for name, r in update_ratio.items():
                layers[name]["update_ratio"] = r
        evals_f.write(json.dumps({"step": step, "tokens": step * tcfg.tokens_per_step, "val_loss": val_loss,
                                  "elapsed_s": elapsed, "pos_loss": [round(v, 4) for v in pos_loss],
                                  "layers": layers, "samples": samples}) + "\n")
        evals_f.flush()
        state = {"model": model.state_dict(), "model_config": dataclasses.asdict(mcfg), "step": step,
                 "val_loss": val_loss}
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, os.path.join(tcfg.out_dir, "best.pt"))
        torch.save({**state, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "loader": train.state(), "rng": torch.get_rng_state(), "best_val": best_val,
                    "elapsed": elapsed}, latest)
        print(f"step {step:>6}  val loss {val_loss:.4f}  (perplexity {math.exp(val_loss):.1f})")
        print(f"   {PROMPTS[0]}{samples[PROMPTS[0]]!r}")

    def keep(step):
        tokens = step * tcfg.tokens_per_step
        torch.save({"model": model.state_dict(), "model_config": dataclasses.asdict(mcfg), "step": step,
                    "tokens": tokens}, os.path.join(tcfg.out_dir, "kept", f"step_{step:06d}_{tokens / 1e6:.0f}M_tokens.pt"))

    if step == 0:
        keep(0)
        check(0, 0.0)

    model.train()
    t_start = time.time() - elapsed_before
    while step < tcfg.max_steps:
        t0 = time.time()
        lr = learning_rate(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for _ in range(tcfg.grad_accum):
            x, y = train.next(tcfg.micro_batch, device)
            with ctx:
                _, loss = fwd(x, y)
            scaler.scale(loss / tcfg.grad_accum).backward()
            loss_sum += loss.item()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item()

        checking = (step + 1) % tcfg.eval_every == 0 or step + 1 == tcfg.max_steps
        if checking:   # keep a copy of the weights to measure how far this step moves each layer
            before = {name: [p.detach().clone() for p in ps] for name, ps in groups.items()}
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0

        metrics_f.write(json.dumps({"step": step, "tokens": step * tcfg.tokens_per_step,
                                    "train_loss": round(loss_sum / tcfg.grad_accum, 5), "lr": lr,
                                    "grad_norm": round(grad_norm, 5), "tokens_per_s": round(tcfg.tokens_per_step / dt),
                                    "epoch": train.epoch, "elapsed_s": round(time.time() - t_start, 1)}) + "\n")
        if step % 10 == 0:
            metrics_f.flush()
            print(f"step {step:>6}/{tcfg.max_steps}  loss {loss_sum / tcfg.grad_accum:.4f}  lr {lr:.2e}  "
                  f"grad norm {grad_norm:.3f}  {tcfg.tokens_per_step / dt:,.0f} tokens/s")
        if any((step - 1) * tcfg.tokens_per_step < t <= step * tcfg.tokens_per_step for t in tcfg.keep_at_tokens) \
                or step == tcfg.max_steps:
            keep(step)
        if checking:
            ratio = {}
            for name, ps in groups.items():
                delta = math.sqrt(sum((p.float() - b.float()).pow(2).sum().item() for p, b in zip(ps, before[name])))
                norm = math.sqrt(sum(p.float().pow(2).sum().item() for p in ps))
                ratio[name] = delta / norm
            del before
            check(step, time.time() - t_start, ratio)

    metrics_f.close()
    evals_f.close()
    hours = (time.time() - t_start) / 3600
    print(f"done: {step:,} steps in {hours:.2f} h, best validation loss {best_val:.4f} "
          f"(perplexity {math.exp(best_val):.1f})" + (f", cost ${hours * tcfg.gpu_cost_per_hour:.2f}" if tcfg.gpu_cost_per_hour else ""))


if __name__ == "__main__":
    main()
