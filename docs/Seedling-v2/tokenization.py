# Seedling — data and tokenization
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: AI for Psychological Measurement. https://psychometrics.ai.
#
# Downloads OpenWebText, trains a byte-level BPE tokenizer on it, and writes every document as one
# long stream of token ids (train.bin, val.bin). Run once before training:
#     python tokenization.py              # 10 GB, for the full run
#     python tokenization.py --gb 0.05    # 50 MB, for a quick test

import argparse
import os

import numpy as np
from tokenizers import ByteLevelBPETokenizer
from tqdm import tqdm

from config import DataConfig

EOT = "<|endoftext|>"   # appended to every document so the model learns where one ends
PARQUET = "datasets/Skylion007/openwebtext@refs%2Fconvert%2Fparquet/plain_text/train/{:04d}.parquet"
N_SHARDS = 80


def download(cfg):
    """Read OpenWebText from Hugging Face's Parquet copy until target_gb of text is saved.
    Documents are separated by a NUL character so their own line breaks are kept."""
    path = os.path.join(cfg.data_dir, "openwebtext.txt")
    if os.path.exists(path):
        print(f"{path} exists, skipping download")
        return path
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    os.makedirs(cfg.data_dir, exist_ok=True)
    fs = HfFileSystem()
    target = int(cfg.target_gb * 1024**3)
    size = 0
    with open(path + ".part", "w", encoding="utf-8") as out, \
         tqdm(total=target, unit="B", unit_scale=True, desc="download") as bar:
        for shard in range(N_SHARDS):
            pf = pq.ParquetFile(fs.open(PARQUET.format(shard), block_size=16 << 20))
            for g in range(pf.num_row_groups):
                for text in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                    text = text.strip().replace("\0", "")
                    if not text:
                        continue
                    out.write(text + "\0")
                    n = len(text.encode("utf-8"))
                    size += n
                    bar.update(n)
                if size >= target:
                    break
            if size >= target:
                break
    os.rename(path + ".part", path)
    return path


def read_docs(path):
    """Yield documents one at a time without loading the whole file into memory."""
    rest = ""
    with open(path, "r", encoding="utf-8") as f:
        while chunk := f.read(1 << 22):
            *docs, rest = (rest + chunk).split("\0")
            yield from docs
    if rest:
        yield rest


def first_gb(docs, gb):
    limit, size = gb * 1024**3, 0
    for doc in docs:
        yield doc
        size += len(doc.encode("utf-8"))
        if size >= limit:
            return


def train_tokenizer(cfg, text_path):
    """Byte-level BPE, the GPT-2 tokenizer type (see the Tokenization chapter)."""
    tok_dir = os.path.join(cfg.data_dir, "tokenizer")
    if not os.path.exists(os.path.join(tok_dir, "vocab.json")):
        os.makedirs(tok_dir, exist_ok=True)
        tok = ByteLevelBPETokenizer()
        tok.train_from_iterator(first_gb(read_docs(text_path), cfg.tokenizer_gb), vocab_size=cfg.tokenizer_vocab,
                                min_frequency=2, special_tokens=[EOT])
        tok.save_model(tok_dir)
    else:
        print("tokenizer exists, skipping training")
    return load_tokenizer(cfg.data_dir)


def load_tokenizer(data_dir="data"):
    tok_dir = os.path.join(data_dir, "tokenizer")
    tok = ByteLevelBPETokenizer(os.path.join(tok_dir, "vocab.json"), os.path.join(tok_dir, "merges.txt"))
    tok.add_special_tokens([EOT])
    return tok


def write_token_files(cfg, text_path, tok):
    """Concatenate all documents, each followed by <|endoftext|>, into one stream of token ids.
    Whole documents go to train or to val, so no article is split between the two."""
    paths = {s: os.path.join(cfg.data_dir, f"{s}.bin") for s in ("train", "val")}
    if all(os.path.exists(p) for p in paths.values()):
        print("train.bin and val.bin exist, skipping tokenization")
        return
    eot = tok.token_to_id(EOT)
    assert tok.get_vocab_size() < 2**16, "token ids are stored as uint16"
    counts = {"train": 0, "val": 0}
    files = {s: open(p, "wb") for s, p in paths.items()}
    doc_no = 0
    docs = []

    def flush():
        nonlocal doc_no
        for enc in tok.encode_batch(docs):
            split = "val" if doc_no % cfg.val_every_n_docs == 0 else "train"
            ids = np.array(enc.ids + [eot], dtype=np.uint16)
            files[split].write(ids.tobytes())
            counts[split] += len(ids)
            doc_no += 1
        docs.clear()

    for doc in tqdm(read_docs(text_path), desc="tokenize", unit=" docs"):
        docs.append(doc)
        if len(docs) == 2000:
            flush()
    flush()
    for f in files.values():
        f.close()
    print(f"{doc_no:,} documents   train tokens {counts['train']:,}   val tokens {counts['val']:,}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gb", type=float, default=DataConfig.target_gb, help="GB of OpenWebText text to download")
    p.add_argument("--data-dir", default=DataConfig.data_dir)
    args = p.parse_args()
    cfg = DataConfig(data_dir=args.data_dir, target_gb=args.gb)
    text_path = download(cfg)
    tok = train_tokenizer(cfg, text_path)
    write_token_files(cfg, text_path, tok)
