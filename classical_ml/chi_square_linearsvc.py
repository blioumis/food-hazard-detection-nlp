
import pandas as pd
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.feature_selection import SelectKBest, chi2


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
tfidf = TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)

# Fit the vocabulary on training data only; reuse it for validation and test data.
tfidf_train = tfidf.fit_transform(train_texts)
tfidf_valid = tfidf.transform(valid_texts)
tfidf_test = tfidf.transform(test_texts)

# Select features separately for each target using training labels only.
selector_hazard = SelectKBest(chi2, k=10000)
selector_product = SelectKBest(chi2, k=10000)
tfidf_train_hazard = selector_hazard.fit_transform(tfidf_train, hazard_train)
tfidf_valid_hazard = selector_hazard.transform(tfidf_valid)
tfidf_test_hazard = selector_hazard.transform(tfidf_test)
tfidf_train_product = selector_product.fit_transform(tfidf_train, product_train)
tfidf_valid_product = selector_product.transform(tfidf_valid)
tfidf_test_product = selector_product.transform(tfidf_test)
vectorization_end = time.time()

# Train separate classifiers for the hazard and product targets.
hazard_model = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000)
product_model = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000)
training_start = time.time()
hazard_model.fit(tfidf_train_hazard, hazard_train)
product_model.fit(tfidf_train_product, product_train)
training_end = time.time()

# Evaluate predictions on the held-out validation split.
hazard_valid_predictions = hazard_model.predict(tfidf_valid_hazard)
product_valid_predictions = product_model.predict(tfidf_valid_product)
st1_score, hazard_f1, product_f1 = calculate_st1_score(hazard_valid, hazard_valid_predictions, product_valid, product_valid_predictions)
print('VALID RESULTS')
print('Hazard macro-F1:', hazard_f1)
print('Product macro-F1 only when hazard is correct:', product_f1)
print('Final ST1-style score:', st1_score)
print('TF-IDF time:', vectorization_end - vectorization_start)
print('Training time:', training_end - training_start)

# Generate predictions for the unlabeled test split.
hazard_test_predictions = hazard_model.predict(tfidf_test_hazard)
product_test_predictions = product_model.predict(tfidf_test_product)
write_submission(test_data, hazard_test_predictions, product_test_predictions, 'submission_baseline4_9.csv')
print('Created file: submission_baseline4_9.csv')
