import argparse
import pickle
import torch
from models import Bigram

device = 'cpu'
with open("meta.pkl", "rb") as file:
    meta = pickle.load(file)
    vocab_size, itos, stoi = meta['vocab_size'], meta['itos'], meta['stoi']
decode = lambda l: ''.join([itos[x] for x in l])
model = Bigram(vocab_size)
state = torch.load("best_model.pth", map_location="cpu")
model.load_state_dict(state)
model.eval()
model.to(device)

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", default=torch.zeros((1, 1), dtype=torch.long))
parser.add_argument("-n", "--max_new_tokens", type=int, default=100)
args = parser.parse_args()

y = decode(model.generate(args.input, min(1000, args.max_new_tokens))[0].tolist())
print(y)
