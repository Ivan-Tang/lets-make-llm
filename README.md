# Lets make GPT

this project is targeted to record how to build gpt/llm on your own step by step.

## Roadmap

- [x] Preparation of dataset
- [x] Bigram Model
- [x] Train Module
- [x] Sample Module
- [x] Ngram Model
- [] Transformer
- [] Sequential/memmap load, ddp...

1.Preparation of dataset
Read input.txt, encode every single string to integer, construct dataset {(s1|s2), (s1, s2|s3) ...}

2.Bigram Model
Bigram model is a model that gives next word based on current word.

3.Train  
We use cross entropy loss in training

4.Sample  
The idea of sample is basically give model a line of "context"
and let the model to generate text afterwards.

5.Ngram Model
we use base-V encoding to make a length (n-1) context a integer.
If a chunk of context have not shown in train but in validation data, then it will be labeled as "<unk>".
