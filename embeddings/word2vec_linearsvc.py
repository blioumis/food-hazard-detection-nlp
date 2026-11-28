
import pandas as pd
import numpy as np
import time
import re
from gensim.models import Word2Vec
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


# Combine the text and metadata; replace missing values with empty strings.
def combine_text_fields(data):
    title = data['title'].fillna('').astype(str)
    country = data['country'].fillna('').astype(str)
    year = data['year'].fillna('').astype(str)
    text = data['text'].fillna('').astype(str)
    document = title + ' ' + text + ' ' + country + ' ' + year
    return document


# Average known word vectors; use a zero vector when no words are known.
def build_document_vectors(token_lists, word2vec_model, vector_size):
    document_vectors = []
    for tokens in token_lists:
        vector_sum = np.zeros(vector_size)
        word_count = 0
        for word in tokens:
            if word in word2vec_model.wv:
                vector_sum = vector_sum + word2vec_model.wv[word]
                word_count = word_count + 1
        if word_count > 0:
            vector = vector_sum / word_count
        else:
            vector = np.zeros(vector_size)
        document_vectors.append(vector)
    return np.array(document_vectors)


# Keep lowercase alphanumeric tokens for Word2Vec.
def tokenize_text(document):
    tokens = re.findall('[a-z0-9]+', document.lower())
    return tokens


# Compute the ST1-style score: product macro-F1 is conditional on correct hazard predictions.
def calculate_st1_score(hazard_true, hazard_pred, product_true, product_pred):
    hazard_true = np.array(hazard_true)
    hazard_pred = np.array(hazard_pred)
    product_true = np.array(product_true)
    product_pred = np.array(product_pred)
    hazard_f1 = f1_score(hazard_true, hazard_pred, average='macro', zero_division=0)
    # Keep only examples with a correctly predicted hazard.
    correct_hazard = []
    for i in range(len(hazard_true)):
        if hazard_true[i] == hazard_pred[i]:
            correct_hazard.append(True)
        else:
            correct_hazard.append(False)
    correct_hazard = np.array(correct_hazard)
    if correct_hazard.sum() == 0:
        product_f1 = 0.0
    else:
        product_f1 = f1_score(product_true[correct_hazard], product_pred[correct_hazard], average='macro', zero_division=0)
    st1_score = (hazard_f1 + product_f1) / 2
    return (st1_score, hazard_f1, product_f1)


# Preserve test IDs and write both predicted categories.
def write_submission(test_data, hazard_predictions, product_predictions, filename):
    submission = pd.DataFrame()
    submission['id'] = test_data['id']
    submission['hazard-category'] = hazard_predictions
    submission['product-category'] = product_predictions
    submission.to_csv(filename, index=False)

# Load the original competition splits from the working directory.
train_data = pd.read_csv('train.csv')
valid_data = pd.read_csv('valid.csv')
test_data = pd.read_csv('test.csv')
train_texts = combine_text_fields(train_data)
valid_texts = combine_text_fields(valid_data)
test_texts = combine_text_fields(test_data)
hazard_train = train_data['hazard-category']
product_train = train_data['product-category']
hazard_valid = valid_data['hazard-category']
product_valid = valid_data['product-category']
embeddings_start = time.time()
tokens_train = []
tokens_valid = []
tokens_test = []
for document in train_texts:
    tokens_train.append(tokenize_text(document))
for document in valid_texts:
    tokens_valid.append(tokenize_text(document))
for document in test_texts:
    tokens_test.append(tokenize_text(document))
vector_size = 300

# Train Word2Vec on training tokens only.
word2vec_model = Word2Vec(sentences=tokens_train, vector_size=vector_size, window=40, min_count=1, sg=1, workers=5, seed=0, epochs=25)
vectors_train = build_document_vectors(tokens_train, word2vec_model, vector_size)
vectors_valid = build_document_vectors(tokens_valid, word2vec_model, vector_size)
vectors_test = build_document_vectors(tokens_test, word2vec_model, vector_size)
embeddings_end = time.time()

# Train separate classifiers for the hazard and product targets.
hazard_model = LinearSVC(C=5.0, class_weight='balanced', max_iter=5000)
product_model = LinearSVC(C=5.0, class_weight='balanced', max_iter=5000)
training_start = time.time()
hazard_model.fit(vectors_train, hazard_train)
product_model.fit(vectors_train, product_train)
training_end = time.time()

# Evaluate predictions on the held-out validation split.
hazard_valid_predictions = hazard_model.predict(vectors_valid)
product_valid_predictions = product_model.predict(vectors_valid)
st1_score, hazard_f1, product_f1 = calculate_st1_score(hazard_valid, hazard_valid_predictions, product_valid, product_valid_predictions)
print('VALID RESULTS')
print('Hazard macro-F1:', hazard_f1)
print('Product macro-F1 only when hazard is correct:', product_f1)
print('Final ST1-style score:', st1_score)
print('Embeddings time:', embeddings_end - embeddings_start)
print('Training time:', training_end - training_start)

# Generate predictions for the unlabeled test split.
hazard_test_predictions = hazard_model.predict(vectors_test)
product_test_predictions = product_model.predict(vectors_test)
write_submission(test_data, hazard_test_predictions, product_test_predictions, 'submission_baseline10_1.csv')
print('Created file: submission_baseline10_1.csv')
