# SMS Spam Classifier

An end-to-end Machine Learning project that classifies SMS messages as **Spam** or **Ham (Legitimate)** using TF-IDF and Logistic Regression.

The project explores text preprocessing, classification, threshold optimization, class imbalance, probability calibration and model deployment.

## Project Overview

Spam messages are a common problem in digital communication. This project aims to build a machine learning model that automatically identifies spam messages while minimizing the chances of incorrectly flagging legitimate messages.

Instead of relying only on accuracy, the project evaluates precision, recall, F1-score, ROC-AUC and Brier score to understand classification performance and probability reliability.

## Dataset

**SMS Spam Collection Dataset**

- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747
- Ham percentage: 86.6%
- Spam percentage: 13.4%

The dataset contains SMS messages labelled as either `ham` or `spam`.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Workflow

1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Text feature extraction using TF-IDF
5. Logistic Regression model training
6. Model evaluation
7. Classification threshold experimentation
8. Probability calibration
9. Class imbalance experimentation
10. Model saving and deployment

## Feature Extraction

Used **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert SMS messages into numerical feature vectors.

Configuration:

- Maximum features: 5,000
- Stop words: English
- Vectorization: TfidfVectorizer

TF-IDF assigns importance to words based on their frequency within a message and their distribution across the dataset.

## Models and Experiments

Three approaches were evaluated:

1. Original Logistic Regression
2. Sigmoid-Calibrated Logistic Regression
3. Class-Weighted Logistic Regression

### Model Comparison

Final test-set results:

| Metric | Original | Calibrated | Balanced |
|---|---:|---:|---:|
| Precision | 0.9697 | **0.9771** | 0.9699 |
| Recall | 0.8591 | 0.8591 | **0.8658** |
| F1-score | 0.9110 | 0.9143 | **0.9149** |
| ROC-AUC | 0.9857 | 0.9848 | **0.9860** |
| Brier Score | 0.0316 | **0.0171** | 0.0340 |

### Final Model Selection

The sigmoid-calibrated Logistic Regression model was selected as the final model.

Reasons:

- Highest precision among the evaluated models.
- Strong F1-score.
- Significantly lower Brier score.
- Reliable probability estimates compared with the original model.

## Threshold Optimization

The default classification threshold of 0.5 was not treated as universally optimal.

Thresholds were evaluated using a separate validation set.

The selection policy was:

**Maximize recall while maintaining at least 98% precision.**

Selected thresholds:

| Model | Selected Threshold |
|---|---:|
| Original Logistic Regression | 0.3 |
| Sigmoid-Calibrated Logistic Regression | 0.6 |
| Balanced Logistic Regression | 0.6 |

The calibrated model achieved the following validation performance at threshold 0.6:

- Precision: 98.08%
- Recall: 85.00%
- F1-score: 0.9107

On the final test set, the calibrated model achieved:

- Precision: 97.71%
- Recall: 85.91%
- F1-score: 0.9143

The difference between validation and test precision highlights why final model performance must be evaluated on unseen data.

## Probability Calibration

Probability calibration was performed using `CalibratedClassifierCV` with sigmoid calibration and five-fold cross-validation.

Brier score comparison:

| Model | Brier Score |
|---|---:|
| Original Logistic Regression | 0.03196 |
| Calibrated Logistic Regression | 0.01778 |

The calibrated model showed approximately 44.4% lower Brier score on validation data.

On the final test set:

| Model | Brier Score |
|---|---:|
| Original Logistic Regression | 0.03159 |
| Calibrated Logistic Regression | 0.01713 |

This represents approximately 45.8% lower Brier score on unseen test data.

## Class Imbalance Experiment

The dataset contains significantly more ham messages than spam messages.

To investigate the effect of class imbalance, Logistic Regression was trained with:

```python
class_weight="balanced"
```

The balanced model achieved a validation F1-score of 0.9298 at threshold 0.6.

However, its final test Brier score was higher than that of the calibrated model.

This experiment demonstrates that improving minority-class classification performance does not necessarily improve probability calibration.

## Project Structure

```text
sms-spam-classifier/
│
├── data/
│   └── README.md
│
├── models/
│   └── spam_classifier.joblib
│
├── notebooks/
│   └── sms_spam_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/sms-spam-classifier.git
```

Navigate to the project directory:

```bash
cd sms-spam-classifier
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\Activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Execute the prediction script:

```bash
python -m src.predict
```

Enter an SMS message when prompted.

Example:

```text
Enter an SMS message:
Congratulations! You have won a free cash prize.

Prediction: SPAM
Spam Probability: 99.87%
```

The probability above is an example from a local prediction run.

## Key Learnings

Through this project, I explored:

- Text preprocessing and TF-IDF vectorization.
- Logistic Regression for binary classification.
- Sigmoid function and decision boundaries.
- Precision, recall and F1-score.
- ROC curves and ROC-AUC.
- Classification threshold optimization.
- Class imbalance and class weighting.
- Probability calibration and Brier score.
- Train-validation-test separation.
- Scikit-learn pipelines.
- Model serialization using Joblib.
- Building a reusable prediction function.

## Limitations and Future Improvements

- Experiment with Naive Bayes and other classification algorithms.
- Explore advanced text representations such as word embeddings.
- Experiment with different regularization strengths.
- Perform more extensive hyperparameter tuning.
- Evaluate performance on newer and more diverse SMS datasets.
- Build a simple web interface using Streamlit or FastAPI.
- Monitor model performance on real-world messages.

## Author

**Atul Kumar Jaiswal**

B.Tech – Data Science and Artificial Intelligence

IIIT Naya Raipur

GitHub: [attuuullll](https://github.com/attuuullll)

---

*This project was developed as part of my hands-on Machine Learning learning journey.*