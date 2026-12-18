import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


class Bigram(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # [B, T, C]

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # idx: [B, T]
            logits, _ = self(idx)
            logits = logits[:, -1, :]  # [B, C]
            probs = F.softmax(logits, dim=-1)  # [B, C] softmax
            idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]
            idx = torch.cat((idx, idx_next), dim=1)  # [B, T+1]

        return idx


class Ngram(nn.Module):
    def __init__(
        self, num_context: int, vocab_size: int, unigram_logp=None, device="cpu"
    ):
        super().__init__()
        self.device = device
        self.vocab_size = vocab_size
        self.table = nn.Embedding(num_context, vocab_size, sparse=True)
        nn.init.zeros_(self.table.weight)
        if unigram_logp is None:
            unigram_logp = torch.zeros(vocab_size)
        self.register_buffer("unigram_logp", unigram_logp)
        self.unigram_logp = unigram_logp

    def forward(self, ctx_ids: torch.Tensor):
        logits = self.table(ctx_ids)
        unk = ctx_ids == 0

        if unk.any():
            logits = logits.clone()
            logits[unk] = self.unigram_logp

        return logits

    def log_probs(self, ctx_ids: torch.Tensor, tgt: torch.Tensor):
        logits = self.forward(ctx_ids)
        logp = F.log_softmax(logits, dim=-1)
        return logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

    def generate(
        self, ctx_window: np.ndarray, NGRAM_N: int, max_new_tokens: int, uniq, remap
    ):
        generated = []
        for _ in range(max_new_tokens):
            weights = self.vocab_size ** np.arange(NGRAM_N - 2, -1, -1, dtype=np.int64)
            key = (ctx_window * weights).sum()

            pos = np.searchsorted(uniq, key)
            found = (pos < len(uniq)) & (uniq[pos] == key)
            if found and remap[pos] != -1:
                ctx_id = remap[pos]
            else:
                ctx_id = 0

            ctx_id = torch.tensor(ctx_id).to(self.device)
            logits = self(ctx_id)
            probs = F.softmax(logits, dim=0)
            idx_next = torch.multinomial(probs, num_samples=1)
            generated.append(idx_next.item())
            ctx_window = np.concatenate([ctx_window[1:], np.array([idx_next.item()])])
        return generated
