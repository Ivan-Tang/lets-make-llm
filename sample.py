import argparse
import pickle

import numpy as np
import torch

from models import Bigram, Ngram

device = "cpu"

with open("data/contexts.pkl", mode="rb") as file:
    contexts = pickle.load(file)
    num_context = contexts["num_context"]
    vocab_size = contexts["vocab_size"]
    unigram_logp = contexts["unigram_logp"]
    NGRAM_N = contexts["n"]
    stoi = contexts["stoi"]
    itos = contexts["itos"]
    uniq = contexts["uniq_train"]
    remap = contexts["remap_train"]
    keep = contexts["keep_train"]

model = Ngram(num_context, vocab_size, unigram_logp)
state = torch.load("best_model.pth", map_location="cpu")
model.load_state_dict(state)
model.eval()
model.to(device)

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", default="")
parser.add_argument("-n", "--max_new_tokens", type=int, default=100)
args = parser.parse_args()

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])
if len(args.input) < NGRAM_N - 1:
    args.input = "hello"
input_data = np.asarray(encode(args.input))

res = model.generate(
    input_data[-NGRAM_N + 1 :], NGRAM_N, min(1000, args.max_new_tokens), uniq, remap
)
y = decode(res)
print(y)
