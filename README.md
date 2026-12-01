---
title: Dell Wine Predictor
sdk: static
app_file: index.html
---
# Dell Wine Predictor
Upload all six files to the root of a public Hugging Face Static Space. Predictions use exported StandardScaler, OneHotEncoder and Logistic Regression parameters. No server or paid compute is needed. The chart uses overall training medians, not premium-only medians. Model scores are not calibrated probabilities.

Verify against the original Colab pipeline before submission: enter the same valid feature values in the browser and in a one-row pandas DataFrame, then compare pipeline.predict and pipeline.predict_proba. Record AI assistance and verification in the project log. Keep the original notebook and joblib in the course repository.
