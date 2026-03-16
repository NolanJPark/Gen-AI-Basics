import torch
import torch.nn as nn
import torch.optim as optim
# The simpler generative model used a context window with a fixed size
# We want a model that maintains memory of previous tokens

# We do this by keeping a hidden state instead of processing tokens independently
# At each time step we calculate h_t = f(Wx_t + Uh_(t-1) + b)
#   - h_t: current hidden state
#   - W: input weight matrix
#   - x_t: current input word embedding
#   - U: recurrent weight matrix
#   - h_(t-1): previous hidden state (memory)

# Pipeline: token -> embedding -> RNN update -> hidden state -> linear layer -> softmax
# Each hidden state contains information from all previous words
# Across time it looks like:
#   x1 -> RNN -> h1, x2 -> RNN -> h2, ...

# Ex. "the cat sat" steps:
#   t = 1: token ("the"), hidden state: (h1)
#   t = 2: token ("cat"), hidden state: (h2)
#   t = 3: token ("sat"), hidden state: (h3)

sentences = [
    "the cat sat on the mat",
    "the dog sat on the rug"
]
words = " ".join(sentences).split() # join sentences then split words to tokenize
vocab = list(set(words)) # create vocabulary
word_to_ix = {word:i for i,word in enumerate(vocab)} # map words to indexes
ix_to_word = {i:word for word,i in word_to_ix.items()} # map indexes to words
vocab_size = len(vocab)

# Convert sentences into index sequences, Ex. "the cat sat" -> [0,1,2]
training_sequences = []
for sentence in sentences:
    tokens = sentence.split()
    indices = [word_to_ix[word] for word in tokens] # convert words to indices
    training_sequences.append(indices)

# Define RNN model:
#   1. Embedding: x_t = E[w_t]
#   2. RNN Update: h_t = tanh(Wx_t + Uh_t_1)
#   3. Output Logits: z_t = Vh_t
class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim) # embedding matrix

        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True) # RNN layer

        self.linear = nn.Linear(hidden_dim, vocab_size) # linear layer maps hidden state to vocabulary logits

    def forward(self, inputs, hidden):

        embeds = self.embedding(inputs) # convert token indexes to embeddings

        output, hidden = self.rnn(embeds, hidden) # run embeddings through RNN

        logits = self.linear(output)

        return logits, hidden

embedding_dim = 10 # size of word vectors
hidden_dim = 20 # size of RNN memory
model = RNNLanguageModel(vocab_size, embedding_dim, hidden_dim)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def init_hidden():
    return torch.zeros(1,1,hidden_dim) # initializes hidden state to zeros

# Training loop
for epoch in range(200):
    total_loss = 0
    for sequence in training_sequences:
        hidden = init_hidden()

        inputs = torch.tensor(sequence[:-1]).unsqueeze(0) # input tokens

        targets = torch.tensor(sequence[1:]).unsqueeze(0) # target tokens

        logits, hidden = model(inputs, hidden) # forward pass

        logits = logits.view(-1, vocab_size) # reshape logits for loss computation
        targets = targets.view(-1)

        loss = loss_fn(logits, targets) # compute cross entropy loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:",epoch,"Loss:",total_loss)

# RNN algorithm: start token -> predict next word -> feed prediction back into model -> repeat
# Text generation
def generate_text(model, start_word, length=10):
    model.eval()
    word = start_word
    hidden = init_hidden()

    result = [word]
    for _ in range(length):
        input_ix = torch.tensor([[word_to_ix[word]]]) # convert word → index

        logits, hidden = model(input_ix, hidden) # forward pass

        probs = torch.softmax(logits[0,-1], dim=0) # get probabilities

        predicted_ix = torch.argmax(probs).item() # choose most probable word

        word = ix_to_word[predicted_ix]

        result.append(word)

    return " ".join(result)

print(generate_text(model,"cat"))
print(generate_text(model,"dog"))

# The limitations of RNN:
#   - Gradients shrink during backpropagation with long sequences causing problems
#   - Tokens are processed sequentially causing training to be slow
#   - Struggles with longer contexts so memory is short
