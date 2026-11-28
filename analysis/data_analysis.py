
import pandas as pd


def print_dataset_info(name, data):
    print('\n==============================')
    print(name)
    print('==============================')
    print('Rows and columns:', data.shape)
    print('\nColumns:')
    print(data.columns.tolist())
    print('\nMissing values per column:')
    print(data.isna().sum())


# Report class counts and percentages to inspect class imbalance.
def print_class_distribution(data, column):
    print('\n==============================')
    print('Distribution for:', column)
    print('==============================')
    print(data[column].value_counts())
    print('\nPercentages:')
    print((data[column].value_counts(normalize=True) * 100).round(2))


# Measure title and text length in words.
def add_text_lengths(data):
    data['title_length'] = data['title'].fillna('').astype(str).apply(lambda x: len(x.split()))
    data['text_length'] = data['text'].fillna('').astype(str).apply(lambda x: len(x.split()))
    return data


def print_text_lengths(name, data):
    print('\n==============================')
    print('Text lengths:', name)
    print('==============================')
    print('\nTitle length:')
    print(data['title_length'].describe())
    print('\nText length:')
    print(data['text_length'].describe())


def print_top_countries(data):
    print('\n==============================')
    print('Most frequent countries in training data')
    print('==============================')
    print(data['country'].value_counts().head(15))

# Load the original competition splits from the working directory.
train_data = pd.read_csv('train.csv')
valid_data = pd.read_csv('valid.csv')
test_data = pd.read_csv('test.csv')
print_dataset_info('TRAIN', train_data)
print_dataset_info('VALID', valid_data)
print_dataset_info('TEST', test_data)
print_class_distribution(train_data, 'hazard-category')
print_class_distribution(train_data, 'product-category')
print('\nUnique hazard categories in training data:', train_data['hazard-category'].nunique())
print('Unique product categories in training data:', train_data['product-category'].nunique())
train_data = add_text_lengths(train_data)
valid_data = add_text_lengths(valid_data)
test_data = add_text_lengths(test_data)
print_text_lengths('TRAIN', train_data)
print_text_lengths('VALID', valid_data)
print_text_lengths('TEST', test_data)
print_top_countries(train_data)
