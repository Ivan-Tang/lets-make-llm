import numpy as np 
import pickle

# load data 
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# tokenize
chars = sorted(list(set(text)))
VOCAB_SIZE = len(chars)
stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

meta = {'vocab_size': VOCAB_SIZE, 'stoi': stoi, 'itos': itos}
with open('meta.pkl', 'wb') as f:
    pickle.dump(meta, f)

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# split
data = np.uint16(encode(text)) 
n = int(0.8*len(data))
train_data = data[:n]
val_data = data[n:]

train_data.tofile("data/train.bin")
val_data.tofile("data/val.bin")




