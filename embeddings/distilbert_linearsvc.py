
import pandas as pd
import numpy as np
import time
import torch
from transformers import AutoTokenizer
from transformers import AutoModel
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


# Extract first-token embeddings in batches without fine-tuning the transformer.
def build_bert_embeddings(texts, tokenizer, bert_model, device, batch_size, max_len):
    all_embeddings = []
    # Switch to evaluation mode; gradients are disabled below with no_grad().
    bert_model.eval()
    text_list = texts.tolist()
    for start in range(0, len(text_list), batch_size):
        end = start + batch_size
        batch_texts = text_list[start:end]
        encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        with torch.no_grad():
            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        # Use the first token as the document representation.
        batch_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(batch_embeddings.cpu().numpy())
    all_embeddings = np.vstack(all_embeddings)
    return all_embeddings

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
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# Use a pretrained DistilBERT encoder as a fixed feature extractor.
bert_model_name = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
bert_model = AutoModel.from_pretrained(bert_model_name)
bert_model.to(device)
bert_train = build_bert_embeddings(train_texts, tokenizer, bert_model, device, batch_size=8, max_len=256)
bert_valid = build_bert_embeddings(valid_texts, tokenizer, bert_model, device, batch_size=8, max_len=256)
bert_test = build_bert_embeddings(test_texts, tokenizer, bert_model, device, batch_size=8, max_len=256)
embeddings_end = time.time()

# Train separate classifiers for the hazard and product targets.
hazard_model = LinearSVC(C=5.0, class_weight='balanced', max_iter=5000)
product_model = LinearSVC(C=5.0, class_weight='balanced', max_iter=5000)
training_start = time.time()
hazard_model.fit(bert_train, hazard_train)
product_model.fit(bert_train, product_train)
training_end = time.time()

# Evaluate predictions on the held-out validation split.
hazard_valid_predictions = hazard_model.predict(bert_valid)
product_valid_predictions = product_model.predict(bert_valid)
st1_score, hazard_f1, product_f1 = calculate_st1_score(hazard_valid, hazard_valid_predictions, product_valid, product_valid_predictions)
print('VALID RESULTS')
print('Hazard macro-F1:', hazard_f1)
print('Product macro-F1 only when hazard is correct:', product_f1)
print('Final ST1-style score:', st1_score)
print('BERT embeddings time:', embeddings_end - embeddings_start)
print('Training time:', training_end - training_start)

# Generate predictions for the unlabeled test split.
hazard_test_predictions = hazard_model.predict(bert_test)
product_test_predictions = product_model.predict(bert_test)
write_submission(test_data, hazard_test_predictions, product_test_predictions, 'submission_baseline15.csv')
print('Created file: submission_baseline15.csv')
