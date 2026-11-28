
import pandas as pd
import numpy as np
import time
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from keras.models import Sequential
from keras.layers import TextVectorization
from keras.layers import Embedding
from keras.layers import Conv1D
from keras.layers import GlobalMaxPooling1D
from keras.layers import Dense
from keras.layers import Dropout
from keras.layers import Input

# Set the original random seed for more consistent runs.
tf.keras.utils.set_random_seed(42)


# Combine the text and metadata; replace missing values with empty strings.
def combine_text_fields(data):
    title = data['title'].fillna('').astype(str)
    country = data['country'].fillna('').astype(str)
    year = data['year'].fillna('').astype(str)
    text = data['text'].fillna('').astype(str)
    document = title + ' ' + text + ' ' + country + ' ' + year
    return document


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


# Build a 1D convolutional classifier with learned embeddings.
def build_cnn_model(max_tokens, max_len, embedding_dim, num_classes):
    model = Sequential()
    model.add(Input(shape=(max_len,)))
    model.add(Embedding(input_dim=max_tokens, output_dim=embedding_dim))
    model.add(Conv1D(filters=386, kernel_size=5, activation='relu'))
    model.add(GlobalMaxPooling1D())
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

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
vectorization_start = time.time()
vectorizer = TextVectorization(max_tokens=30000, output_mode='int', output_sequence_length=300)

# Learn the vocabulary from training texts only.
vectorizer.adapt(np.array(train_texts))
x_train = vectorizer(np.array(train_texts)).numpy()
x_valid = vectorizer(np.array(valid_texts)).numpy()
x_test = vectorizer(np.array(test_texts)).numpy()
vectorization_end = time.time()
encoder_hazard = LabelEncoder()
hazard_train_encoded = encoder_hazard.fit_transform(hazard_train)
hazard_valid_encoded = encoder_hazard.transform(hazard_valid)
encoder_product = LabelEncoder()
product_train_encoded = encoder_product.fit_transform(product_train)
product_valid_encoded = encoder_product.transform(product_valid)

# Train separate classifiers for the hazard and product targets.
hazard_model = build_cnn_model(max_tokens=30000, max_len=300, embedding_dim=100, num_classes=len(encoder_hazard.classes_))
product_model = build_cnn_model(max_tokens=30000, max_len=300, embedding_dim=100, num_classes=len(encoder_product.classes_))
training_start = time.time()
hazard_model.fit(x_train, hazard_train_encoded, epochs=10, batch_size=32, validation_data=(x_valid, hazard_valid_encoded))
product_model.fit(x_train, product_train_encoded, epochs=10, batch_size=32, validation_data=(x_valid, product_valid_encoded))
training_end = time.time()
hazard_valid_prob = hazard_model.predict(x_valid)
product_valid_prob = product_model.predict(x_valid)
hazard_valid_classes = np.argmax(hazard_valid_prob, axis=1)
product_valid_classes = np.argmax(product_valid_prob, axis=1)
hazard_valid_predictions = encoder_hazard.inverse_transform(hazard_valid_classes)
product_valid_predictions = encoder_product.inverse_transform(product_valid_classes)
st1_score, hazard_f1, product_f1 = calculate_st1_score(hazard_valid, hazard_valid_predictions, product_valid, product_valid_predictions)
print('VALID RESULTS')
print('Hazard macro-F1:', hazard_f1)
print('Product macro-F1 only when hazard is correct:', product_f1)
print('Final ST1-style score:', st1_score)
print('TextVectorization time:', vectorization_end - vectorization_start)
print('Training time:', training_end - training_start)
hazard_test_prob = hazard_model.predict(x_test)
product_test_prob = product_model.predict(x_test)
hazard_test_classes = np.argmax(hazard_test_prob, axis=1)
product_test_classes = np.argmax(product_test_prob, axis=1)
hazard_test_predictions = encoder_hazard.inverse_transform(hazard_test_classes)
product_test_predictions = encoder_product.inverse_transform(product_test_classes)
write_submission(test_data, hazard_test_predictions, product_test_predictions, 'submission_baseline11_2.csv')
print('Created file: submission_baseline11_2.csv')
