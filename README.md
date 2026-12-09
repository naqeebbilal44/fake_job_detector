# AI-Based Fake Job and Internship Scam Detection System

A web application that checks a pasted job or internship description and
estimates whether it is **Likely Genuine**, **Suspicious** or
**Potentially Fraudulent**. It combines a machine learning model with simple,
explainable rule checks and shows the reasons behind every result.

> This tool is a screening aid. It cannot guarantee that a posting is genuine
> or fake. Always verify a company through its official website.

## Features

- Paste a posting and get a risk score (0 to 100%) with a coloured verdict
- Clear reasons for every red flag found
- Words from the posting that pushed the ML model towards "fraudulent"
- Scan history stored in SQLite (view, delete one, or clear all)
- Real model metrics (accuracy, precision, recall, F1) shown on the page
- Runs fully offline. No paid or external AI APIs

## Tech stack

Python, Flask, scikit-learn, pandas, NumPy, SQLite, HTML, CSS, JavaScript.

## Project structure

```
fake-job-detector/
├── app.py               Flask routes and score combination
├── train_model.py       Trains and evaluates the ML model
├── text_utils.py        Text cleaning shared by training and the app
├── rules.py             Rule-based red flag checks
├── database.py          SQLite functions for scan history
├── requirements.txt
├── dataset/             Put fake_job_postings.csv here
├── model/               model.pkl and metrics.json are created here
├── database/            scans.db is created here automatically
├── templates/index.html
└── static/
    ├── css/style.css
    └── js/main.js
```

## Setup

1. Create and activate a virtual environment, then install packages:

   ```
   python3 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Download the dataset **Real / Fake Job Posting Prediction** (EMSCAD) from
   https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
   and place `fake_job_postings.csv` inside the `dataset/` folder.

3. Train the model:

   ```
   python train_model.py
   ```

   This prints accuracy, precision, recall and F1 on the test set and saves
   `model/model.pkl` and `model/metrics.json`.

4. Start the app:

   ```
   python app.py
   ```

   Open http://127.0.0.1:5001 in your browser.

(Windows PowerShell may need `python` instead of `python3`.)

## How it works

1. **Cleaning** (`text_utils.py`): lowercase, replace links and emails with
   placeholder words, remove symbols.
2. **ML model** (`train_model.py`): TF-IDF turns text into numbers and Logistic
   Regression predicts the probability that a posting is fraudulent. The data is
   split 80/20 with a stratified split, and `class_weight="balanced"` handles the
   fact that fraudulent postings are only about 5% of the dataset.
3. **Rule checks** (`rules.py`): seven groups of checks (fee requests, personal
   or financial information, unrealistic pay, scam wording, contact details,
   missing company information, unprofessional style). Each finding has a weight.
4. **Final score** (`app.py`):

   ```
   risk = 0.6 * ML score + 0.4 * rule score
   ```

   If the posting asks for money or for bank/ID details, the risk is raised to at
   least 70%. Verdicts: below 35% Likely Genuine, 35 to 65% Suspicious, 65% and
   above Potentially Fraudulent.

## Limitations

- The dataset is mostly English-language postings from outside India. Common
  Indian scam patterns (WhatsApp contact, registration fees, Gmail recruiters)
  are therefore mainly caught by the rule checks, not the ML model.
- Rules use keyword matching, so unusual wording can be missed and a genuine
  posting can occasionally be flagged.
- The weights and thresholds are chosen by hand, not learned from data.
- Scam wording changes over time. The model should be retrained with newer data.

## Possible improvements

- Add a labelled set of Indian job scam messages to the training data
- Compare Naive Bayes, SVM and Random Forest using cross-validation
- Tune the score weights and thresholds on a validation set
- Add a feedback button so users can correct wrong verdicts

See `VIVA_NOTES.md` for explanations and likely viva questions.
