import torch
import torch.nn as nn
import torch.optim as optim
# We now build a simple model that predicts the next token in a sequence
# For our examples sentence "the cat sat on the mat", we model:
#   P(sentence) = P(w1, w2, ..., wn)
# Meaning:
#   - P(the)*
#   - P(cat | the)*
#   - P(sat | the cat)*
#   - P(on | the cat sat)*
#   - ...
# So the training becomes predicting the next token given previous tokens

# We do this by converting sentences into training data:
#   - input: the, target: cat
#   - input: the cat, target: sat
#   - ...

# Architecture: tokens -> embedding layer -> average context representation -> linear layer -> softmax
#   - embedding layer: x_i = E[w_i]
#   - average context rep: h = 1/k sum(x_i)
#   - linear layer: z = Wh + b
#   - softmax: P(token) = softmax(z)
# CE for loss function

sentences = [
    "the cat sat on the mat",
    "the dog sat on the rug"
]

words = " ".join(sentences).split() # join sentences then split them
vocab = list(set(words)) # create vocabulary list
word_to_ix = {word:i for i,word in enumerate(vocab)} # map words to indexes
ix_to_word = {i:word for word,i in word_to_ix.items()} # map indexes to words
vocab_size = len(vocab)

# Generate training data
#   context: ["the", "cat"]
#   target: "sat"
context_size = 2
training_data = []
for sentence in sentences:
    tokens = sentence.split()
    for i in range(len(tokens) - context_size):
        context = tokens[i:i+context_size] # context words
        target = tokens[i+context_size] # target word to predict
        training_data.append((context,target))

# Define the language model
class NeuralLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, context_size):
        super().__init__()

        self.embeddings = nn.Embedding(vocab_size, embedding_dim) # embedding matrix

        self.linear = nn.Linear(embedding_dim * context_size, vocab_size) # fully connected layer

    def forward(self, inputs):
        embeds = self.embeddings(inputs) # convert tokens to embeddings
        embeds = embeds.view(1, -1) # flatten embeddings into one vector
        logits = self.linear(embeds) # compute logits for vocabulary
        return logits

# Initialize model
embedding_dim = 10
model = NeuralLanguageModel(vocab_size, embedding_dim, context_size)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(200):
    total_loss = 0
    for context,target in training_data:

        context_ix = torch.tensor( # convert context words to indices
            [word_to_ix[w] for w in context],
            dtype=torch.long
        )

        target_ix = torch.tensor([word_to_ix[target]]) # convert target word to index

        logits = model(context_ix) # forward pass

        loss = loss_fn(logits, target_ix) # compute cross entropy loss

        optimizer.zero_grad() # reset gradients

        loss.backward() # backpropagation

        optimizer.step() # update parameters

        total_loss += loss.item()

    print("Epoch:",epoch,"Loss:",total_loss)

# Now that we're trained we can generate text, all this one does is predict the next work in a sentence
def generate_text(model, start_words, max_length=10):
    context = start_words.split()
    for _ in range(max_length):
        context_ix = torch.tensor( # convert context to indices
            [word_to_ix[w] for w in context[-context_size:]]
        )

        logits = model(context_ix) # get model predictions

        probs = torch.softmax(logits, dim=1) # convert logits to probabilities

        predicted_ix = torch.argmax(probs).item() # choose most probable token

        next_word = ix_to_word[predicted_ix]

        context.append(next_word)

    return " ".join(context)

print(generate_text(model,"the cat"))

# Pipeline: context words -> embeddings -> neural network -> prob distribution over vocab -> next token

# Limitations:
#   - Limited context since it can only see a fixed window size
#   - Can't remember earlier parts of a sentence for more context
#   - Scales poorly with larger text