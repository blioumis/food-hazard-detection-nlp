# Food Hazard Detection - NLP

A Python-based natural language processing project for the classification
of food recall reports, combining classical machine learning, text
representation techniques and deep learning.

Developed as an academic team project for the Natural Language Processing
course at the University of Ioannina.

The project focuses on predicting food hazard and product categories,
handling class imbalance and comparing different text classification
approaches using the official ST1 evaluation methodology.

The best original Kaggle public leaderboard ST1 score was **0.77480**,
achieved using TF-IDF and balanced Linear Support Vector Classifiers.

## Project Scope and Contribution

The project was developed for the Food Hazard Detection ST1 challenge,
based on SemEval 2025 Task 9.

The competition provided the original datasets, target categories,
evaluation metric and submission requirements.

The student team's contribution included:

- Exploratory data analysis
- Text preprocessing and metadata integration
- Implementation of the ST1-style evaluation metric
- Classical machine learning classifiers
- TF-IDF feature extraction and hyperparameter experimentation
- Feature selection and dimensionality reduction
- Word2Vec and pretrained DistilBERT text representations
- Convolutional and recurrent neural network classifiers
- Local validation and generation of competition submissions
- Comparative analysis and technical documentation

This portfolio edition contains 16 selected Python scripts representing
the main approaches investigated during the original coursework.

## Features

- Analysis of dataset structure, missing values and class distributions
- Prediction of 10 hazard categories and 22 product categories
- Word unigram and bigram feature extraction
- Class imbalance handling through balanced class weights
- Independent classifiers for the two target labels
- Chi-square feature selection and latent semantic analysis
- Word embeddings and pretrained transformer embeddings
- CNN, GRU, LSTM and SimpleRNN text classification
- Macro-F1 and ST1-style validation metrics
- Training and feature extraction timing
- CSV submission generation

## Technologies and Tools

### Programming Language

- Python

### Data Processing

- pandas
- NumPy

### Machine Learning and NLP

- scikit-learn
- Gensim (Word2Vec)
- Hugging Face Transformers (DistilBERT)

### Deep Learning

- TensorFlow
- Keras
- PyTorch (pretrained DistilBERT inference)

### Evaluation Platform

- Kaggle

## Dataset

The original competition dataset contains food recall reports and
associated metadata.

| Dataset | Records | Columns | Purpose |
| --- | ---: | ---: | --- |
| `train.csv` | 5,082 | 11 | Model training |
| `valid.csv` | 565 | 11 | Local validation |
| `test.csv` | 997 | 7 | Competition predictions |
| **Total** | **6,644** | | |

### Input Features

The initial baseline uses only the report title.

The final model combines the following fields into a single text input:

- `title`
- `text`
- `country`
- `year`

Missing values in these fields are replaced with empty strings.
The original experiments also explored adding day and month, but
this did not improve the best public score.

### Target Categories

| Target | Number of Classes |
| --- | ---: |
| `hazard-category` | 10 |
| `product-category` | 22 |

The dataset exhibits a long-tail class distribution. For example,
allergens and biological hazards occur more frequently than migration
hazards. Rare product categories also have fewer training examples.

The data analysis script examines split sizes, columns, missing
values, class counts and percentages, document lengths and frequent
countries.

The original datasets are not included in this repository.

## Model Architecture and Processing Pipeline

The selected models use the original training, validation and test
splits. The two target categories are predicted independently.

```text
Food recall reports and metadata
              |
      Text preprocessing
              |
     Feature representation
              |
      +-------+-------+
      |               |
 Hazard classifier   Product classifier
      |               |
      +-------+-------+
              |
   Validation and ST1-style score
              |
      Test-set predictions
```

Vocabulary fitting, supervised feature selection, dimensionality
reduction and learned Word2Vec representations are fitted on the
training split. The same transformations are applied to validation
and test data.

## Evaluation Methodology

The local ST1-style metric is calculated as the average of:

1. Macro-F1 for `hazard-category` across the validation set.
2. Macro-F1 for `product-category`, restricted to examples for which
   the hazard category was predicted correctly.

```text
ST1 = (Hazard Macro-F1 + Conditional Product Macro-F1) / 2
```

If no hazard predictions are correct, the conditional product score
is set to zero.

Macro-F1 gives equal weight to the classes represented in the metric
rather than allowing frequent classes to dominate the evaluation.

The conditional product score is an evaluation rule, not a cascading
classifier architecture.

## Implemented Models

### Classical Machine Learning

| Method | Configuration |
| --- | --- |
| Baseline LinearSVC | Title-only TF-IDF, word unigrams and bigrams |
| Optimized LinearSVC | Full text and metadata, balanced class weights, C=5 |
| Chi-square LinearSVC | Separate SelectKBest selectors, 10,000 features per target |
| SVD LinearSVC | TruncatedSVD with 300 components |
| Logistic Regression | TF-IDF, C=1 |
| Multinomial Naive Bayes | TF-IDF, alpha=0.1 |
| Bernoulli Naive Bayes | Binary CountVectorizer, alpha=0.1 |
| k-Nearest Neighbors | TF-IDF, 5 neighbors, cosine distance |
| Decision Tree | TF-IDF, balanced class weights, random_state=0 |

### Word and Transformer Embeddings

Word2Vec uses skip-gram embeddings trained on the original training
texts. Documents are represented by averaging their known word
vectors before classification with LinearSVC.

| Word2Vec Parameter | Value |
| --- | --- |
| Vector size | 300 |
| Window size | 40 |
| Minimum word count | 1 |
| Epochs | 25 |
| Workers | 5 |
| Seed | 0 |

DistilBERT uses the pretrained `distilbert-base-uncased` model in
evaluation mode to extract first-token embeddings. The transformer
is not fine-tuned. Two balanced LinearSVC classifiers are trained
on the resulting representations.

| DistilBERT Parameter | Value |
| --- | --- |
| Maximum sequence length | 256 |
| Batch size | 8 |
| Classifier C | 5.0 |

### Deep Learning

The neural models use integer text sequences, learned word embeddings
and separate multiclass classifiers for the two targets.

| Model | Architecture |
| --- | --- |
| CNN | Embedding, Conv1D (386 filters, kernel size 5), GlobalMaxPooling1D, Dropout, Dense |
| GRU | Embedding, GRU (128 units), Dropout, Dense |
| LSTM | Embedding, LSTM (128 units), Dropout, Dense |
| SimpleRNN | Embedding, SimpleRNN (128 units), Dropout, Dense |

| Shared Parameter | Value |
| --- | --- |
| Maximum vocabulary size | 30,000 |
| Sequence length | 300 |
| Embedding dimension | 100 |
| Dropout | 0.5 |
| Output activation | Softmax |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Epochs | 10 |
| Batch size | 32 |
| Random seed | 42 |

## Best-Performing Model

The final approach uses two independent balanced LinearSVC models
trained on word-level TF-IDF features.

The implementation is located in:

`classical_ml/optimized_linearsvc.py`

| Component | Setting |
| --- | --- |
| Text fields | `title`, `text`, `country`, `year` |
| TF-IDF | `lowercase=True`, `stop_words="english"` |
| Word n-grams | `(1, 2)` |
| Minimum document frequency | `3` |
| Maximum features | `50000` |
| Sublinear term frequency | `True` |
| Classifiers | Two independent `LinearSVC` models |
| Regularization parameter | `C=5.0` |
| Class weighting | `class_weight="balanced"` |
| Maximum iterations | `5000` |

## Experimental Results

The following results are the original Kaggle public leaderboard ST1
scores documented in Section 13 of the team's academic report.
They are not accuracy values or newly measured validation results.

| Script | Approach | Original submission ID | Public ST1 |
| --- | --- | --- | ---: |
| `classical_ml/optimized_linearsvc.py` | Word TF-IDF, balanced LinearSVC | baseline4_10 | **0.77480** |
| `classical_ml/chi_square_linearsvc.py` | TF-IDF, chi-square feature selection, LinearSVC | baseline4_9 | 0.74082 |
| `deep_learning/cnn.py` | Improved 1D CNN | baseline11_2 | 0.70913 |
| `classical_ml/baseline_linearsvc.py` | Title-only TF-IDF, LinearSVC | baseline1 | 0.67172 |
| `classical_ml/svd_linearsvc.py` | TF-IDF, TruncatedSVD/LSI, LinearSVC | baseline4_8 | 0.58911 |
| `embeddings/word2vec_linearsvc.py` | Mean Word2Vec embeddings, LinearSVC | baseline10_1 | 0.58424 |
| `classical_ml/knn.py` | TF-IDF, kNN with cosine distance | baseline8 | 0.55659 |
| `classical_ml/decision_tree.py` | TF-IDF, balanced decision tree | baseline9 | 0.54106 |
| `embeddings/distilbert_linearsvc.py` | Pretrained DistilBERT embeddings, LinearSVC | baseline15 | 0.50440 |
| `classical_ml/logistic_regression.py` | TF-IDF, logistic regression | baseline4_LogisticReg | 0.47832 |
| `classical_ml/bernoulli_naive_bayes.py` | Binary count features, BernoulliNB | baseline7 | 0.43231 |
| `classical_ml/multinomial_naive_bayes.py` | TF-IDF, MultinomialNB | baseline6_3 | 0.42480 |
| `deep_learning/gru.py` | GRU classifier | baseline14 | 0.35211 |
| `deep_learning/lstm.py` | LSTM classifier | baseline12 | 0.18222 |
| `deep_learning/simple_rnn.py` | Simple recurrent neural network | baseline13 | 0.07118 |

### LinearSVC Improvements

| Experimental Stage | Original Public ST1 |
| --- | ---: |
| Title-only baseline | 0.67172 |
| Full text and metadata | 0.71702 |
| Balanced class weights | 0.73515 |
| Tuned TF-IDF configuration (min_df=3, 50,000 features) | 0.76024 |
| **Optimized LinearSVC (C=5.0)** | **0.77480** |

Other experiments in the original report included character n-grams,
additional chi-square configurations and alternative hyperparameters.
The corresponding scripts are not all included in this curated edition.
The included chi-square script is baseline4_9 (0.74082), not
baseline4_7 (0.74902).

### Original Execution Times

| Operation | Reported Time |
| --- | ---: |
| Final TF-IDF feature creation and transformation | 2.68 s |
| Training both final LinearSVC classifiers | 2.94 s |
| Training the improved CNN classifiers | 265.91 s |

These measurements were recorded during the original experiments and
depend on the execution environment.

## Findings and Limitations

The strongest original public leaderboard result was obtained with
TF-IDF and balanced LinearSVC rather than the more complex neural
or embedding-based approaches.

The original experiments indicate that:

- Full report text provides useful classification information.
- Balanced class weights help address unequal class frequencies.
- Feature extraction and regularization settings affect performance.
- The improved CNN performs better than the recurrent neural baselines
  in the original experiments, but requires more training time.

Rare categories remain difficult to learn. Independent classifiers
do not explicitly model dependencies between the two labels, and
TF-IDF has limitations in capturing semantic similarity.

The best configuration was selected using the public leaderboard.
Its score should not be interpreted as an independently measured
private-test score.

Neural models and multithreaded Word2Vec can produce different
results across runs and software environments.

## Post-Submission Improvements

Following the original academic submission, the project was
prepared for portfolio presentation.

The improvements include:

- English variable and function names
- Improved source code comments and formatting
- Removal of student registration numbers
- Descriptive filenames and organization of selected implementations
- Dependency configuration and Git exclusion rules
- Improved project documentation

These improvements were prepared with AI-assisted code review and
revisions. The original model logic, hyperparameters, evaluation
methodology and dataset splits were preserved.

Static syntax and structural checks were performed during the cleanup.
The models were not retrained or executed again for this edition.
All reported performance results originate from the original coursework.

This statement concerns post-submission assistance only and does not
replace the original competition's tool-usage disclosure requirements.

## Technical Skills

The project demonstrates experience with:

- Python Programming
- Natural Language Processing
- Exploratory Data Analysis
- Supervised Machine Learning
- Text Classification
- Feature Engineering
- TF-IDF and N-grams
- Class Imbalance Handling
- Feature Selection
- Dimensionality Reduction
- Word Embeddings
- Transformer Embeddings
- Convolutional and Recurrent Neural Networks
- Model Evaluation and Experimental Comparison
- Hyperparameter Experimentation
- Technical Documentation
- Team Collaboration

## Project Structure

```text
food-hazard-detection-nlp/
├── analysis/
│   └── data_analysis.py
├── classical_ml/
│   ├── baseline_linearsvc.py
│   ├── optimized_linearsvc.py
│   ├── chi_square_linearsvc.py
│   ├── svd_linearsvc.py
│   ├── logistic_regression.py
│   ├── multinomial_naive_bayes.py
│   ├── bernoulli_naive_bayes.py
│   ├── knn.py
│   └── decision_tree.py
├── embeddings/
│   ├── word2vec_linearsvc.py
│   └── distilbert_linearsvc.py
├── deep_learning/
│   ├── cnn.py
│   ├── gru.py
│   ├── lstm.py
│   └── simple_rnn.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python in an environment compatible with the required libraries
- Authorized copies of the original competition dataset

The exact original library versions were not recorded in the supplied
report. The dependency list is therefore unpinned, and compatibility
with a new environment has not been verified.

### Environment Setup

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell, activate it using:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies for the classical machine learning models:

```bash
python -m pip install pandas numpy scikit-learn
```

To install the dependencies for all selected approaches in a compatible
environment:

```bash
python -m pip install -r requirements.txt
```

The Word2Vec, neural network and DistilBERT scripts require their
respective additional libraries. DistilBERT downloads its pretrained
model on first use and uses CUDA if available, otherwise CPU.

### Dataset Configuration

Obtain the original splits from the
[Food Hazard Detection competition](https://www.kaggle.com/competitions/nlp-053-cse-uoi-2026-food-hazard-detection)
in accordance with the applicable rules.

Place `train.csv`, `valid.csv` and `test.csv` in the repository root.
The files are excluded from version control by `.gitignore`.

### Running Data Analysis

```bash
python analysis/data_analysis.py
```

### Running the Best-Performing Model

```bash
python classical_ml/optimized_linearsvc.py
```

The script prints the hazard macro-F1, conditional product macro-F1,
ST1-style validation score and execution times. It generates
`submission_baseline4_10.csv` with the following columns:

- `id`
- `hazard-category`
- `product-category`

### Running Alternative Models

For example:

```bash
python classical_ml/baseline_linearsvc.py
python embeddings/word2vec_linearsvc.py
python deep_learning/cnn.py
```

Run the scripts from the repository root so that the original relative
dataset paths can be resolved. Each model retains its original
submission filename. Generated submissions are ignored by Git.

## Academic Information

- University: University of Ioannina
- Department: Computer Science and Engineering
- Course: Natural Language Processing
- Academic Year: 2025-2026
- Project Type: Academic Team Project
- Team Size: 2 students
- Programming Language: Python
- Competition: Food Hazard Detection ST1
- Best Original Public ST1 Score: 0.77480

## Team Collaboration

This project was developed collaboratively by a team of two students,
with both members contributing to the implementation, experimentation
and evaluation of the machine learning and deep learning models.

## Copyright and Attribution

The original competition datasets and assignment requirements were
provided through the Natural Language Processing course and the
associated Kaggle challenge.

The student-developed source code and original experimental results
are attributed to the student project contributors.

Rights to the datasets, pretrained models and third-party libraries
remain with their respective rights holders.

This repository is prepared for educational and portfolio purposes.
The datasets, trained models and hidden-test predictions are not
included. Public distribution of the competition code remains subject
to the applicable competition rules, permissions and licensing terms.

All rights reserved for the original student-developed source code and
documentation. No open-source license is granted for those contributions.

The student-developed material may not be presented as another person's
own work or falsely attributed to someone other than its contributors.
Reuse or redistribution requires the permission of the relevant rights
holders, except as otherwise permitted by applicable law or the GitHub
platform terms.
