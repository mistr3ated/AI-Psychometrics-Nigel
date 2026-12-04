# Seedling

A small GPT-style language model (12 layers, 12 heads, 768-dimensional embeddings, about 124M parameters) written from the ground up in PyTorch and trained on OpenWebText. It accompanies the chapter *Building an LLM from scratch* on [psychometrics.ai](https://psychometrics.ai/llm-training).

| File | What it does | Book chapter |
|---|---|---|
| `config.py` | All settings: model size, batch size, learning rate, token budget | |
| `tokenization.py` | Downloads OpenWebText, trains a byte-level BPE tokenizer, writes the token stream | Tokenization |
| `forward_pass.py` | The model: embeddings, attention, MLP, LayerNorm, residuals, tied output layer | How LLMs learn (2 of 4): Forward pass |
| `optimization.py` | AdamW and the learning rate schedule | How LLMs learn (4 of 4): Optimization |
| `training.py` | The training loop: loss, back propagation, updates, validation, checkpoints, logging | How LLMs learn (3 of 4): Back propagation |
| `generation.py` | Generates text from a trained model | |
| `plots.py` | Draws the figures of the training run | |
| `cloud_run.sh` | Runs everything on a rented GPU | |

## Run it

```bash
pip install -r requirements.txt

python tokenization.py           # about 10 GB of text; use --gb 0.05 for a quick test
python training.py               # add --gpu-cost 1.50 (your hourly price) to record the cost
python plots.py                  # figures and a summary in figures/
python generation.py --prompt "The sky is"
```

On a rented GPU (A100 or H100), `bash cloud_run.sh 1.50` does all three steps in the background (1.50 is the hourly price, used for the cost figure); follow it with `tail -f prep.log` and then `tail -f train.log`. Copies of the model at 10M, 30M, 100M, 300M and 1B tokens, plus the untrained and final models, are kept in `run/kept/`.

If training stops, `python training.py --resume` continues from the last checkpoint. On a GPU with less memory, lower the batch and raise the accumulation so their product stays the same, e.g. `--micro-batch 8 --grad-accum 32`.

A quick test on a laptop (Apple silicon or CPU):

```bash
python tokenization.py --gb 0.05
python training.py --tokens 8e6 --micro-batch 4 --grad-accum 4 --eval-every 50 --eval-batches 11 --warmup 50
python plots.py
```

## Licence

Shared under a Creative Commons Attribution-NonCommercial 4.0 International License. Please cite: Guenole, N. (2025). *Psychometrics.ai: AI for Psychological Measurement*. https://psychometrics.ai.
