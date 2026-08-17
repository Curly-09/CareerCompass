# Career Compass
**ML-based Career Prediction & Course Recommendation System**

IAC Global Professional Internship - Machine Learning domain
Intern: Sairaj Ambekar (IP-11586)

Career Compass predicts the most suitable IT job role for a student from their
aptitude and interest profile, then recommends relevant courses for that career.
A classical ML model and a deep-learning model are trained and compared; the
best model is served through a Streamlit web app.

## Project structure
```
CareerCompass/
  app.py                     # Streamlit app (form -> predict -> recommend courses)
  requirements.txt
  PS2_Dataset.csv            # place the dataset here (6901 x 20)
  src/
    preprocess.py            # build + save preprocessing pipeline and train/test splits
    train_ml.py              # LogisticRegression + RandomForest, saves the best
    train_dl.py              # Keras feed-forward network (softmax, 12 classes)
    evaluate.py              # compares ML vs DL, saves confusion matrices
    course_recommendations.py# role -> recommended courses mapping
  artifacts/                 # generated: models, encoders, metadata, metrics
```

## Setup
Python **3.12** is required (TensorFlow 2.16.1 supports Python 3.9-3.12).
```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the pipeline (in order)
```bash
python src/preprocess.py     # -> artifacts/preprocessor.joblib, splits.joblib, ...
python src/train_ml.py       # -> artifacts/model_ml.joblib, metrics_ml.json
python src/train_dl.py       # -> artifacts/model_dl.keras, metrics_dl.json
python src/evaluate.py       # -> artifacts/cm_ml.png, cm_dl.png, metrics_summary.json
```

## Run the tests
```bash
pytest -q            # 7 smoke tests: dataset, artifacts, preprocessor, model, courses, metrics
```

## Launch the app
```bash
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub (public).
2. On https://share.streamlit.io, create a new app pointing at `app.py`.
3. In **Advanced settings**, set the Python version to **3.12** to match `requirements.txt`.
4. Commit the generated `artifacts/` folder (it is not git-ignored) so the app can
   load the model. `model_ml.joblib` is ~12 MB, well under GitHub's 100 MB limit.

## Note on accuracy
This PS2 dataset has very weak correlation between the input features and the
target job role (near-zero mutual information across all features). Test accuracy for every model therefore sits at chance level (7.8-8.8%) and is
statistically indistinguishable from the 9.12% majority-class baseline, given a
cross-validation spread of +/- 0.96 percentage points. Note that on macro F1 -
the class-balanced metric appropriate here - all trained models (0.075-0.087)
beat the baseline (0.0139) by a wide margin, because the baseline scores zero on
eleven of the twelve roles. This is an inherent property of the (synthetic) dataset and is
documented honestly in the Project Report and Lessons Learnt Log. The deliverable
demonstrates a correct and complete ML pipeline, test suite and application.
