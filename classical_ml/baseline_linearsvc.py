
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


# Use only the title for the initial baseline.
def extract_title(data):
    document = data['title'].fillna('').astype(str)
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
train_texts = extract_title(train_data)
valid_texts = extract_title(valid_data)
test_texts = extract_title(test_data)
hazard_train = train_data['hazard-category']
product_train = train_data['product-category']
hazard_valid = valid_data['hazard-category']
product_valid = valid_data['product-category']
tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)

# Fit the vocabulary on training data only; reuse it for validation and test data.
tfidf_train = tfidf.fit_transform(train_texts)
tfidf_valid = tfidf.transform(valid_texts)
tfidf_test = tfidf.transform(test_texts)

# Train separate classifiers for the hazard and product targets.
hazard_model = LinearSVC(C=1.0, max_iter=5000)
product_model = LinearSVC(C=1.0, max_iter=5000)
hazard_model.fit(tfidf_train, hazard_train)
product_model.fit(tfidf_train, product_train)

# Evaluate predictions on the held-out validation split.
hazard_valid_predictions = hazard_model.predict(tfidf_valid)
product_valid_predictions = product_model.predict(tfidf_valid)
st1_score, hazard_f1, product_f1 = calculate_st1_score(hazard_valid, hazard_valid_predictions, product_valid, product_valid_predictions)
print('VALID RESULTS')
print('Hazard macro-F1:', hazard_f1)
print('Product macro-F1 only when hazard is correct:', product_f1)
print('Final ST1-style score:', st1_score)

# Generate predictions for the unlabeled test split.
hazard_test_predictions = hazard_model.predict(tfidf_test)
product_test_predictions = product_model.predict(tfidf_test)
write_submission(test_data, hazard_test_predictions, product_test_predictions, 'submission_baseline1.csv')
print('Created file: submission_baseline1.csv')
