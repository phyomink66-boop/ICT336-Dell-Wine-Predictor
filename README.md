# ICT336 – Dell Wine Quality Predictor

## Project Overview

This machine learning project predicts whether a wine is premium or standard based on laboratory measurements.

## Live Website

https://huggingface.co/spaces/willi6609113/ICT336-Dell-Wine-Predictor

## Machine Learning Model

- Algorithm: Balanced Logistic Regression
- Dataset: UCI Wine Quality
- Training samples: 4,256
- Testing samples: 1,064
- Best hyperparameter: C = 0.03

## Model Performance

| Metric | Result |
|---|---:|
| Test F1 | 0.5263 |
| Baseline F1 | 0.1667 |
| Precision | 0.3941 |
| Recall | 0.7921 |
| Fairness gap | 0.0891 |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Google Colab
- HTML, CSS and JavaScript
- Hugging Face Spaces

## Deployment

The trained Logistic Regression parameters and preprocessing values are exported to JSON. The Static website performs predictions directly in the browser using JavaScript.

## Dataset

UCI Wine Quality Dataset:
https://archive.ics.uci.edu/dataset/186/wine+quality

## Limitations

The model is intended for preliminary wine quality screening, not as a replacement for professional tasting.

## Team

Group Dell – ICT336 Machine Learning
Rangsit University
