import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ... (Data preparation and tokenization steps) ...

# 1. Define the Model
class SimpleLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, text):
        embedded = self.embedding(text)
        output, hidden = self.gru(embedded)
        prediction = self.fc(output)
        return prediction

# 2. Instantiate Model, Loss, Optimizer
vocab_size = 10000 # Example
embedding_dim = 128
hidden_dim = 256
num_layers = 2

model = SimpleLanguageModel(vocab_size, embedding_dim, hidden_dim, num_layers)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 3. Training Loop (example)
# Assuming train_dataloader is prepared
# for epoch in range(num_epochs):
#     for inputs, targets in train_dataloader:
#         optimizer.zero_grad()
#         outputs = model(inputs)
#         loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))
#         loss.backward()
#         optimizer.step()
#     print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# 4. Inference (example)
# def generate_text(model, tokenizer, prompt, max_length=50):
#     model.eval()
#     input_ids = tokenizer.encode(prompt, return_tensors='pt')
#     generated_ids = input_ids
#     for _ in range(max_length):
#         with torch.no_grad():
#             outputs = model(generated_ids)
#             next_token_logits = outputs[:, -1, :]
#             next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
#             generated_ids = torch.cat((generated_ids, next_token_id), dim=1)
#     return tokenizer.decode(generated_ids[0])