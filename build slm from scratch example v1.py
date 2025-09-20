import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters
BATCH_SIZE = 4 # Number of independent sequences to process in parallel
BLOCK_SIZE = 8 # Maximum context length for predictions
LEARNING_RATE = 1e-3
MAX_ITERS = 1000
EVAL_INTERVAL = 100
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EVAL_ITERS = 200
N_EMBD = 32

# Set seed for reproducibility
torch.manual_seed(1337)

# Load and preprocess the data
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Get all unique characters in the text and create mappings
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s] # Encoder: string to list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # Decoder: list of integers to string

# Split the data into training and validation sets
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Data loading
def get_batch(split):
    data = train_data if split == 'train' else val_data
    # Get random starting indices for the batches
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    x, y = x.to(DEVICE), y.to(DEVICE)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        tok_emb = self.token_embedding_table(idx) # (B, T, C) -> Batch, Time, Channels
        logits = self.lm_head(tok_emb) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # Crop idx to the last BLOCK_SIZE tokens
            idx_cond = idx[:, -BLOCK_SIZE:]
            # Get the predictions
            logits, loss = self(idx_cond)
            # Focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
    
    # Instantiate the model and optimizer
model = BigramLanguageModel(vocab_size)
m = model.to(DEVICE)
optimizer = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE)

# Training loop
for iter in range(MAX_ITERS):
    # Every few iterations, evaluate the loss on train and val sets
    if iter % EVAL_INTERVAL == 0 or iter == MAX_ITERS - 1:
        losses = estimate_loss(m)
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Get a batch of data
    xb, yb = get_batch('train')

    # Forward pass and loss calculation
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Generate text from the trained model
context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
generated_text = m.generate(context, max_new_tokens=100)[0].tolist()
print("\nGenerated text:")
print(decode(generated_text))

"""

python train slm model from scratch example
This Python example demonstrates how to train a small, character-level language model from scratch using the PyTorch library. This approach is highly educational and simplifies the process by using a small vocabulary, making it feasible to run on a standard laptop CPU. 
A character-level model is one of the most basic types of language models. It learns to predict the next character in a sequence based on the previous characters, which is a core concept that scales up to larger models. 
Before you begin
This code is based on the popular nanoGPT repository and requires a minimal set of libraries to run. 
First, install the necessary library:
sh
pip install torch
Use code with caution.

Next, create a simple text file for the training data. For this example, we'll use a small version of Shakespeare. Create a file named input.txt with the following content: 
txt
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved.
Use code with caution.

1. Basic configuration and data loading
This initial code handles the dataset loading, tokenization, and prepares the data for training. The model will treat every unique character as a "token". 
python
import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters
BATCH_SIZE = 4 # Number of independent sequences to process in parallel
BLOCK_SIZE = 8 # Maximum context length for predictions
LEARNING_RATE = 1e-3
MAX_ITERS = 1000
EVAL_INTERVAL = 100
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EVAL_ITERS = 200
N_EMBD = 32

# Set seed for reproducibility
torch.manual_seed(1337)

# Load and preprocess the data
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Get all unique characters in the text and create mappings
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s] # Encoder: string to list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # Decoder: list of integers to string

# Split the data into training and validation sets
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Data loading
def get_batch(split):
    data = train_data if split == 'train' else val_data
    # Get random starting indices for the batches
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    x, y = x.to(DEVICE), y.to(DEVICE)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
Use code with caution.

2. Define the SLM architecture
For this minimal example, we use a simple "Bag of Words" (BoW) model. Instead of a complex transformer with self-attention, this model uses a single embedding layer and a linear layer. The embedding layer turns token IDs into vectors, which are then used by the linear layer to predict the next token. 
python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        tok_emb = self.token_embedding_table(idx) # (B, T, C) -> Batch, Time, Channels
        logits = self.lm_head(tok_emb) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # Crop idx to the last BLOCK_SIZE tokens
            idx_cond = idx[:, -BLOCK_SIZE:]
            # Get the predictions
            logits, loss = self(idx_cond)
            # Focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
Use code with caution.

3. Training the model
The training loop handles the optimization, loss calculation, and printing progress. 
python
# Instantiate the model and optimizer
model = BigramLanguageModel(vocab_size)
m = model.to(DEVICE)
optimizer = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE)

# Training loop
for iter in range(MAX_ITERS):
    # Every few iterations, evaluate the loss on train and val sets
    if iter % EVAL_INTERVAL == 0 or iter == MAX_ITERS - 1:
        losses = estimate_loss(m)
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Get a batch of data
    xb, yb = get_batch('train')

    # Forward pass and loss calculation
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Generate text from the trained model
context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
generated_text = m.generate(context, max_new_tokens=100)[0].tolist()
print("\nGenerated text:")
print(decode(generated_text))
Use code with caution.




How this works
Character Tokenization: Instead of word-based tokens, we create a vocabulary from every unique character in the text.
Dataset Preparation: The text is encoded into a sequence of integers. This is split into train_data and val_data for training and evaluation.
Data Loading (get_batch): This function randomly samples BATCH_SIZE chunks of the data, each of length BLOCK_SIZE. Each chunk becomes an input (x) where the targets (y) are the same chunk shifted by one position. The model learns to predict y[i] from x[i].
Model Architecture (BigramLanguageModel):
nn.Embedding: This layer maps each token integer to a high-dimensional vector.
nn.Linear: A linear layer projects the embedding vectors back to the size of the vocabulary, providing the "logits" (the model's prediction scores for each possible next character).
Forward Pass: The forward() method takes the input token IDs, looks up their embeddings, and passes them through the linear layer to get the logits. If targets are provided, it computes the cross-entropy loss.
Training Loop: This is a standard PyTorch training loop where the model is run on batches of data, the loss is calculated, and the optimizer updates the model's weights via backpropagation.
Inference (generate): The generate() method uses the trained model to create new text. It takes a starting token and repeatedly:
Uses the current sequence to get the model's predictions.
Samples the next token based on the prediction probabilities.
Appends the new token to the sequence and repeats
"""