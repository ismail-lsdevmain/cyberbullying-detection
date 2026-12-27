# Cyberbullying Detection System

An AI-powered text classification demo built for the MCA AI/ML major project, Amity University Online (2025–26). Author: Mohd Ismail.

This repository is a maintained fork of the [original project](https://github.com/mdismailweb/cyberbullying-detection). The results below are from a revised reproducible experiment, rather than the original submission.

## Revised evaluation

| Source and split | Rows |
| --- | ---: |
| Source tweets | 47,692 |
| Unique usable texts | 43,425 |
| Training | 34,740 |
| Held-out test | 8,685 |

| Model | Held-out accuracy | Weighted F1 | Macro F1 | 5-fold training CV accuracy |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes | 88.23% | 85.33% | 64.78% | 88.20% |
| SVM | 88.74% | 88.21% | 74.82% | 88.48% |
| Logistic Regression | 89.23% | 87.49% | 71.18% | 88.90% |
| Random Forest | 89.28% | 88.12% | 73.50% | 89.04% |

Majority-class test accuracy: **85.76%**. Random Forest had the highest test accuracy; the original demo remains a Naive Bayes classifier. The data is imbalanced, and the demo is not a production moderation system. See [results.json](results.json) for exact counts, model metrics and confusion matrices, and [metrics.csv](metrics.csv) for the summary.

## Reproduce

1. Download the CSV from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) (raw data is not included).
2. Install dependencies: `pip install -r requirements.txt`.
3. Run `python train.py cyberbullying_tweets.csv --out .`.
4. Run `streamlit run app.py`.
5. Run `python test_demo.py` to test the Streamlit UI.

The revised experiment maps five positive labels to one binary class, excludes empty/conflicting texts, deduplicates before splitting and fits TF-IDF within each training fold. The test set is held out. Model probabilities are not calibrated confidence scores.

## Files

- `train.py` — data processing, training and evaluation.
- `training_notebook.ipynb` — interactive experiment and results.
- `app.py` — Streamlit demo loading the fitted model pipeline.
- `models/` — fitted Naive Bayes pipeline and evaluation metadata.
- `results.json`, `metrics.csv` — verified evaluation outputs.
- `test_demo.py` — smoke test.

## Original deployment

The [original Streamlit demo](https://cyberbullying-detection-ismail.streamlit.app/) remains linked to the previous repository and may display historical metrics. The revised fork has not been deployed to Streamlit Cloud.

## Academic details

- Author: Mohd Ismail
- Institution: Amity University Online
- MCA specialization: Artificial Intelligence and Machine Learning
- Session: 2025–26
- Original project guide: Mr. Sahabe Alam, Senior Software Developer

License: MIT.
