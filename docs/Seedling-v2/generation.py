# Seedling — text generation
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: AI for Psychological Measurement. https://psychometrics.ai.
#
#     python generation.py --prompt "The sky is"
#     python generation.py --sweep          # the four page prompts at several temperatures

import argparse

import torch

from config import ModelConfig
from forward_pass import Seedling
from tokenization import load_tokenizer

PROMPTS = [
    "Intelligence is the ability to",
    "The best career advice I ever received is",
    "The sky is",
    "An elephant is bigger than a",
]


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=40, temperature=0.8, top_p=0.9, seed=1974):
    """Sample one token at a time. Temperature rescales the logits; top-p (nucleus sampling,
    Holtzman et al., 2020) keeps the smallest set of tokens whose probabilities add up to p."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    ids = tok.encode(prompt).ids
    eot = tok.token_to_id("<|endoftext|>")
    vocab = tok.get_vocab_size()
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-model.cfg.seq_len:]], device=device)
        logits, _ = model(x)
        logits = logits[0, -1, :vocab].float().cpu() / temperature
        probs = logits.softmax(-1)
        sorted_p, order = probs.sort(descending=True)
        keep = sorted_p.cumsum(-1) - sorted_p < top_p
        sorted_p = sorted_p * keep
        next_id = order[torch.multinomial(sorted_p / sorted_p.sum(), 1, generator=gen)].item()
        if next_id == eot:
            break
        ids.append(next_id)
    model.train(was_training)
    return tok.decode(ids[len(tok.encode(prompt).ids):])


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Seedling(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="run/best.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--prompt")
    p.add_argument("--tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=1974)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    tok = load_tokenizer(args.data_dir)
    prompts = [args.prompt] if args.prompt else PROMPTS
    temps = [0.5, 0.8, 1.0] if args.sweep else [args.temperature]
    for prompt in prompts:
        for t in temps:
            text = generate(model, tok, prompt, args.tokens, t, args.top_p, args.seed)
            print(f"[T={t}] {prompt}{text}\n")
