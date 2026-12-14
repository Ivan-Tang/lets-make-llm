import numpy as np 
import pickle
import torch
from models import Bigram
# TODO: load config from config.py 

batch_size = 4
block_size = 8
device = 'cpu'

# load data 
with open("meta.pkl", "rb") as file:
    meta = pickle.load(file)
    vocab_size, itos, stoi = meta['vocab_size'], meta['itos'], meta['stoi']

train_data = torch.tensor(np.memmap("data/train.bin", dtype=np.uint16, mode='r'), dtype=torch.long)
val_data = torch.tensor(np.memmap("data/val.bin", dtype=np.uint16, mode='r'), dtype=torch.long)

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    
    return x, y 

model = Bigram(vocab_size)
epochs = 100
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    best_val_loss = float('inf')
    xtrain, ytrain = get_batch('train')
    logits, train_loss = model(xtrain, ytrain)
    optimizer.zero_grad(set_to_none=True)
    train_loss.backward()
    optimizer.step()
    xval, yval = get_batch('val')
    logits, val_loss = model(xval, yval)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
    print(f"epoch: {epoch}, train_loss: {train_loss.item()}, val_loss: {val_loss.item()}")


    
