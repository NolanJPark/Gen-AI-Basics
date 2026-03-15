import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Generative models operate on token vectors where we convert text into numerical features

# The pipeline is text -> numerical features -> logistic regression -> prediction
# For the sake of this code we'll be tokenizing so we can classify sentences as positive and negative
data = {
    "text": [
        "I love this movie",
        "This movie was fantastic",
        "I hated this movie",
        "This movie was terrible",
        "Amazing film",
        "Awful film"
    ],
    "label": [1,1,0,0,1,0] # 1 = positive, 0 = negative
}
df = pd.DataFrame(data) #convert data to a dataframe we can work with

# We need to convert sentences like "Hello there" to a vector like x = [x1, x2, ..., xn]

# We do this by tokenizing the sentence first, and the simplest representation is bag-of-words
# Bag-of-words does this by counting how many times each word appears
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"]) # creates the bag-of-words matrix: documents x vocabulary

# We then perform logistic regression with our datas labels and X as our inputs
# To split our data we use train_test_split() from scikit which takes out features, labels, and % of data as test
X_train, X_test, y_train, y_test = train_test_split(
    X, df["label"], test_size=0.2
)

# Make a logistic regression model with scikit and then fir the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Then make predictions with our test data to determine the accuracy
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# We then assign each word an importance to being positive or negative, i.e. 0 or 1
feature_names = vectorizer.get_feature_names_out()
weights = model.coef_[0]

# Print out weights and then test the model
for word, weight in zip(feature_names, weights):
    print(word, weight)
text = ["I love this film"]
X_new = vectorizer.transform(text)
print(model.predict(X_new))

# Bag-of-words has problems through:
#   - The order of words is lost so "dog bites man" has the same vector as "man bites dog"
#   - Vector design for tracking instances of each word isn't scaleable
#   - Semantic words and relationships between words isn't taken into account


