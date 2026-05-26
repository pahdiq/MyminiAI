import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import os
import sys
import json
import random
import numpy as np


#hyperparameters
training_stage = "dolly" # "wiki" first, then switch to "dolly"
mode = "train" # "ask" = chat, "train" = train

batch_size = 32
gradient_accumulation_steps = 2
block_size = 256
max_iters = 20000 if training_stage == "wiki" else 3000
eval_interval = 500 if training_stage == "wiki" else 150
learning_rate = 3e-4 if training_stage == "wiki" else 3e-5
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 100
n_embd = 768
n_head = 12
n_layer = 8
dropout = 0.1
grad_clip = 1.0

if training_stage == "wiki":
    data_path = 'input_wiki_abstracts.txt'
    checkpoint_path = 'checkpointwiki2.pt'
    base_checkpoint_path = None
else:
    data_path = 'databricks-dolly-15k.txt'
    checkpoint_path = 'checkpointdolly_v3.pt'
    base_checkpoint_path = 'checkpointwiki2.pt'

if device == 'cuda':
    torch.set_float32_matmul_precision('high')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


print("Started")


encoding_name = "gpt2"
enc = tiktoken.get_encoding(encoding_name)
vocab_size = enc.n_vocab

encode = lambda s: enc.encode(s)
decode = lambda l: enc.decode(l)

random.seed(1337)

if training_stage == "wiki":
    token_cache_path = f"{os.path.splitext(data_path)[0]}_{encoding_name}_tokens.pt"
    token_cache_meta_path = f"{token_cache_path}.json"

    source_meta = {
        "data_path": data_path,
        "size": os.path.getsize(data_path),
        "mtime": os.path.getmtime(data_path),
        "encoding_name": encoding_name,
    }

    cache_is_current = False
    if os.path.exists(token_cache_path) and os.path.exists(token_cache_meta_path):
        with open(token_cache_meta_path, "r", encoding="utf-8") as f:
            cache_meta = json.load(f)
        cache_is_current = cache_meta == source_meta

    if cache_is_current:
        print(f"Loading cached wiki tokens from {token_cache_path}")
        data = torch.load(token_cache_path, map_location="cpu")
    else:
        print(f"Tokenizing {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()

        tokens = enc.encode_to_numpy(text)
        data = torch.from_numpy(tokens.astype(np.int64, copy=False))

        torch.save(data, token_cache_path)
        with open(token_cache_meta_path, "w", encoding="utf-8") as f:
            json.dump(source_meta, f, indent=2)
        print(f"Saved cached wiki tokens to {token_cache_path}")

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    print(f"Loaded wiki tokens: train {len(train_data):,}, val {len(val_data):,}")

    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))

        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1:i+block_size+1] for i in ix])

        return x.to(device), y.to(device)

else:
    examples = []

    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)

            instruction = item.get('instruction', '').strip()
            context = item.get('context', '').strip()
            response = item.get('response', '').strip()

            if not instruction or not response:
                continue

            if context:
                prompt = f"### Instruction:\n{instruction}\n\n### Context:\n{context}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

            answer = f"{response}\n\n### End\n"

            prompt_ids = encode(prompt)
            answer_ids = encode(answer)
            full_ids = prompt_ids + answer_ids

            if len(full_ids) > block_size + 1:
                continue

            x_ids = full_ids[:-1]
            y_ids = []

            for token_position, token_id in enumerate(full_ids[1:], start=1):
                if token_position < len(prompt_ids):
                    y_ids.append(-100)
                else:
                    y_ids.append(token_id)

            pad_len = block_size - len(x_ids)
            x_ids = x_ids + [0] * pad_len
            y_ids = y_ids + [-100] * pad_len

            examples.append((
                torch.tensor(x_ids, dtype=torch.long),
                torch.tensor(y_ids, dtype=torch.long),
            ))

    random.shuffle(examples)

    n = int(0.9 * len(examples))
    train_examples = examples[:n]
    val_examples = examples[n:]

    print(f"Loaded {len(train_examples)} training examples and {len(val_examples)} validation examples")

    def get_batch(split):
        data = train_examples if split == 'train' else val_examples
        ix = torch.randint(len(data), (batch_size,))

        x = torch.stack([data[i][0] for i in ix])
        y = torch.stack([data[i][1] for i in ix])

        return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd,  n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )


    def forward(self, x):
        return self.net(x)
    
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)


    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x





class Coit_AI(nn.Module):

    def __init__(self,):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        


    def forward(self, idx, targets=None):
        B, T = idx.shape


        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)


        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets, ignore_index=-100)

        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
model = Coit_AI()
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

def save_checkpoint(iter, loss):
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iter': iter,
        'loss': loss.item() if loss is not None else None,
        'vocab_size': vocab_size,
        'encoding_name': encoding_name,
        'hyperparameters': {
            'batch_size': batch_size,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'block_size': block_size,
            'learning_rate': learning_rate,
            'n_embd': n_embd,
            'n_head': n_head,
            'n_layer': n_layer,
            'dropout': dropout,
            'training_stage': training_stage,
        }
    }
    torch.save(checkpoint, checkpoint_path)



start_iter = 0

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_iter = checkpoint['iter'] + 1

    print(f"Loaded checkpoint from iteration {start_iter} with loss {checkpoint['loss']}")

elif base_checkpoint_path is not None and os.path.exists(base_checkpoint_path):
    checkpoint = torch.load(base_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    start_iter = 0
    print("Loaded Wikipedia checkpoint as base. Starting Dolly fine-tune from step 0.")

else:
    print("No checkpoint found. Starting from scratch.")

target_iter = start_iter + max_iters
running_loss = 0.0
running_loss_steps = 0

def ask_loop():
    model.eval()

    print("Ask me something. Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            break

        prompt = f"### Instruction:\n{question}\n\n### Response:\n"

        context = torch.tensor(
            [encode(prompt)],
            dtype=torch.long,
            device=device
        )

        with torch.no_grad():
            output = m.generate(context, max_new_tokens=150)

        full_text = decode(output[0].tolist())

        answer = full_text[len(prompt):]

        # Stop display at the training stop marker if the model emits it.
        answer = answer.split("### End")[0]
        answer = answer.split("### Instruction:")[0]
        answer = answer.strip()

        print(f"\nAI: {answer}")


if mode == "ask":
    ask_loop()
    sys.exit()

for iter in range(start_iter, target_iter):

    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        save_checkpoint(iter, torch.tensor(losses['val']))

        

    optimizer.zero_grad(True)
    step_loss = 0.0

    for micro_step in range(gradient_accumulation_steps):
        xb, yb = get_batch('train')

        logits, loss = model(xb, yb)
        step_loss += loss.item()
        loss = loss / gradient_accumulation_steps
        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    running_loss += step_loss / gradient_accumulation_steps
    running_loss_steps += 1

    if iter % 100 == 0 and iter > start_iter:
        print(f"step {iter}: recent batch loss {running_loss / running_loss_steps:.4f}")
        running_loss = 0.0
        running_loss_steps = 0


                                                                          

if training_stage == "wiki":
    sample_prompt = "The Earth is"
else:
    sample_prompt = "### Instruction:\nWhat is gravity?\n\n### Response:\n"

context = torch.tensor([encode(sample_prompt)], dtype=torch.long, device=device)
model.eval()
with torch.no_grad():
    output = m.generate(context, max_new_tokens=100)
print(decode(output[0].tolist()))
