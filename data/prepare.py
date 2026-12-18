import pickle

import numpy as np
import torch

# load data
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# tokenize
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# split
data = np.asarray(encode(text))
n = int(0.8 * len(data))
train_data = data[:n]
val_data = data[n:]

# TODO: load from config
NGRAM_N = 4
MIN_FREQ = 2


def make_window(arr, n):
    w = np.lib.stride_tricks.sliding_window_view(arr, n)  # [T-n+1, n]
    return w[:, :-1].astype(np.int64), w[:, -1].astype(np.int64)


train_ctx, train_tgt = make_window(train_data, NGRAM_N)
val_ctx, val_tgt = make_window(val_data, NGRAM_N)

# base-V encode
weights = V ** np.arange(NGRAM_N - 2, -1, -1, dtype=np.int64)
train_keys = (train_ctx * weights).sum(axis=1)  # [T-n+1, n-1] * [n-1, ] -> [T-n+1]
val_keys = (val_ctx * weights).sum(axis=1)  # [T-n+1, n-1] * [n-1, ] -> [T-n+1]

uniq, inverse = np.unique(train_keys, return_inverse=True)
freq = np.bincount(inverse, minlength=len(uniq))
keep = freq >= MIN_FREQ

remap = np.full(len(uniq), -1, dtype=np.int64)
remap[keep] = np.arange(1, keep.sum() + 1)
train_ctx_ids = remap[inverse]
train_ctx_ids[train_ctx_ids == -1] = 0  # <unk>

# use train_uniq/remap to encode val
pos = np.searchsorted(uniq, val_keys)
pos_clip = np.clip(pos, 0, len(uniq) - 1)
found = uniq[pos_clip] == val_keys
valid = found & (remap[pos_clip] != -1)
val_ctx_ids = np.zeros(len(val_keys), dtype=np.int64)
val_ctx_ids[valid] = remap[pos_clip[valid]]

num_context = int(keep.sum()) + 1

# calc unigram logp
EPS = 1e-9
counts = np.bincount(train_tgt, minlength=V).astype(np.float64)
unigram_logp = torch.tensor(
    np.log(counts + EPS) - np.log(counts.sum() + EPS * V), dtype=torch.float32
)

np.save("data/train_ctx.npy", train_ctx_ids)
np.save("data/train_tgt.npy", train_tgt)
np.save("data/val_ctx.npy", val_ctx_ids)
np.save("data/val_tgt.npy", val_tgt)

with open("data/contexts.pkl", "wb") as f:
    pickle.dump(
        {
            "n": NGRAM_N,
            "min_freq": MIN_FREQ,
            "vocab_size": V,
            "num_context": num_context,
            "uniq_train": uniq,
            "remap_train": remap,
            "keep_train": keep,
            "unigram_logp": unigram_logp,
            "stoi": stoi,
            "itos": itos,
        },
        f,
    )

n_train = len(train_ctx_ids)
n_val = len(val_ctx_ids)
train_unk = int((train_ctx_ids == 0).sum())
val_unk = int((val_ctx_ids == 0).sum())

print(f"NGRAM_N: {NGRAM_N}, vocab_size: {V}, num_context: {num_context}")
print(
    f"train samples: {n_train}, train unks: {train_unk}, percentage: {100 * train_unk / n_train}%"
)
print(
    f"val samples: {n_val}, val unks: {val_unk}, percentage: {100 * val_unk / n_val} %"
)
