import torch # core pytorch library for tensors and nn
import torch.nn as nn # neural network module for layers and loss functions
import torch.optim as optim # optimization algorithms
# Bag-of-words isn't scaleable nor does it catpure language properly, so we introduce embedding
# Instead of a sparse vector we introduce dense vectors: E ∈ R^(Vxd)
#   - V = Vocabulary size, basically the number of words, characters, etc. in the vector
#   - d = Embedding dimensions (500-1000 typically), the length of the numerical vector representing a word

# Each word is a row in the matrix:
#   cat → [0.12, -0.77, 0.91]
#   dog → [0.10, -0.72, 0.85]
#   car → [-0.54, 0.22, -0.91]
# Similar words end up closer numerically in vector space: embedding(word_i)=E_i
vocab_size = 10000
embedding_dim = 100
embedding = nn.Embedding(vocab_size, embedding_dim) # creates a 10000 x 100 vector

# Embeddings aren't manually designed by context prediction, the method used here is Word2Vec
# Word2Vec's idea is words appearing in similar contexts should have similar vectors
#   Ex. "the cat sat on the mat"
#   - (cat → the)
#   - (cat → sat)
#   - (sat → cat)
#   - (sat → on)
#   - ...
# This trains the model to predict context words

# The mathematical objective is given center word w_c we want to predict context word w_o
# Probability: P(w_o | w_c), modeled using softmax
#   z = v_wo * v_wc
#   v means its the embedding of the word, and the dot product (*) measures similarity
#   Larger dot product equals a higher probability

# Trained using the cross entropy loss function, L = -log(P(w_o | w_c))

# Word2Vec operates like a tiny neural network
#   one-hot word -> embedding layer -> linear output layer -> softmax
sentences = [
    "the cat sat on the mat",
    "the dog sat on the rug"
]

words = " ".join(sentences).split() # join sentences into one string, then split into words
vocab = list(set(words)) #creates a list of the individual words
word_to_ix = {word:i for i,word in enumerate(vocab)} # map words to index
ix_to_word = {i:word for word,i in word_to_ix.items()} # map index to words

vocab_size = len(vocab)

# Generate training pairs
window_size = 2
pairs = [] # (center, context) pairs
for sentence in sentences:
    tokens = sentence.split() # split sentences into words
    for i, word in enumerate(tokens):
        for j in range(-window_size, window_size + 1): # look at words around center within window
            if j != 0 and 0 <= i + j < len(tokens): # skip center
                context = tokens[i + j]
                pairs.append((word, context))
# This creates pairs like ("cat", "the")

# This class acts as the neural model for Word2Vec
class Word2Vec(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim) # embedding matrix E
        self.linear = nn.Linear(embedding_dim, vocab_size) # linear output layer

    def forward(self, x):
        embedded = self.embedding(x) # convert word index -> embedding vector
        output = self.linear(embedded) # predict logits for all words

        return output

# Training setup
embedding_dim = 10 # dimension of each word vector
model = Word2Vec(vocab_size, embedding_dim) # create nn
loss_fn = nn.CrossEntropyLoss() # cross entropy loss function
optimizer = optim.Adam(model.parameters(), lr=0.01) # Adam performs gradient descent with adaptive learning rate

# Training loop:
#   center word -> embedding vector -> predict context word -> compute loss -> update embeddings
for epoch in range(200):

    total_loss = 0

    for center, context in pairs:
        center_ix = torch.tensor([word_to_ix[center]]) # center word -> index tensor
        context_ix = torch.tensor([word_to_ix[context]]) # context word -> index tensor

        logits = model(center_ix) # forward pass

        loss = loss_fn(logits, context_ix) # compute CE loss

        optimizer.zero_grad() # clear gradients
        loss.backward() # backpropagation
        optimizer.step() # update weights

        total_loss += loss.item()

    print("Epoch:", epoch, "Loss:", total_loss)

# Inspecting the learned embeddings
embeddings = model.embedding.weight.data # extract matrix
print(embeddings[word_to_ix["cat"]])

# Measuring similarity
import torch.nn.functional as F
cat_vec = embeddings[word_to_ix["cat"]]
dog_vec = embeddings[word_to_ix["dog"]]
similarity = F.cosine_similarity(cat_vec, dog_vec, dim=0)
print(similarity)

# Imbeddings are a far more practical way of representing sentences
# Vectors can now encode relationships and can be directly fed into networks

