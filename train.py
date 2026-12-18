import pickle

import numpy as np
import torch
import torch.nn.functional as F

from models import Bigram, Ngram

# TODO: load config from config.py

batch_size = 2048
block_size = 8
device = "cpu"

# load data
with open("meta.pkl", "rb") as file:
    meta = pickle.load(file)
    vocab_size, itos, stoi = meta["vocab_size"], meta["itos"], meta["stoi"]

V = vocab_size

train_ctx = torch.from_numpy(np.load("data/train_ctx.npy"))
train_tgt = torch.from_numpy(np.load("data/train_tgt.npy"))
val_ctx = torch.from_numpy(np.load("data/val_ctx.npy"))
val_tgt = torch.from_numpy(np.load("data/val_tgt.npy"))

with open("data/contexts.pkl", mode="rb") as file:
    context = pickle.load(file)
    num_context = context["num_context"]
    unigram_logp = context["unigram_logp"]


def eval_ppl(model, ctx, tgt):
    model.eval()
    nll, tok = 0, 0
    with torch.no_grad():
        for i in range(0, len(ctx), batch_size):
            c = ctx[i : i + batch_size]
            t = tgt[i : i + batch_size]
            nll += F.cross_entropy(model(c), t, reduction="sum").item()
            tok += len(c)
    model.train()
    return np.exp(nll / tok)


model = Ngram(num_context, V, unigram_logp).to(device)
epochs = 100
optimizer = torch.optim.SparseAdam(model.parameters(), lr=1e-3)
best_val_loss = float("inf")

train_ctx = train_ctx.to(device)
train_tgt = train_tgt.to(device)
val_ctx = val_ctx.to(device)
val_tgt = val_tgt.to(device)

for epoch in range(epochs):
    model.train()

    perm = torch.randperm(len(train_ctx))
    train_loss = torch.zeros((), device=device, dtype=torch.float32)
    for i in range(0, len(train_ctx), batch_size):
        idx = perm[i : i + batch_size]
        c = train_ctx[idx]
        t = train_tgt[idx]
        logits = model.forward(c)
        loss = F.cross_entropy(logits, t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_loss += loss.detach()

    train_loss = (train_loss / len(train_ctx)).item()

    model.eval()
    val_loss = torch.zeros((), device=device, dtype=torch.float32)
    for i in range(0, len(val_ctx), batch_size):
        c = val_ctx[i : i + batch_size]
        t = val_tgt[i : i + batch_size]
        logits = model.forward(c)
        loss = F.cross_entropy(logits, t)
        val_loss += loss

    val_loss = (val_loss / len(val_ctx)).item()
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
    print(f"epoch: {epoch}, train_loss: {train_loss}, val_loss: {val_loss}")
