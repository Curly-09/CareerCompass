---
version: 1
project: CareerCompass
stack: [python, scikit-learn, tensorflow, streamlit]
auto_skills: []
---

# CareerCompass Project Context

## About this project
ML-based career prediction and course recommendation system for students.
Predicts one of 12 IT job roles from aptitude/interest features, then
recommends relevant courses (Coursera, Google, etc.).

Grounded in IEEE paper "Career Compass: A Career Path Recommender using Machine Learning".

## Architecture rules
- Pipeline order: preprocess -> train_ml -> train_dl -> evaluate -> app
- All artifacts saved to `artifacts/` directory
- Streamlit app loads artifacts at runtime (cached)
- 12 target classes, ~6900 samples, 19 input features
- Near-zero mutual information between features and target (inherent dataset property)

## Code conventions
- Python 3.10+
- Single underscore for private functions
- `SEED = 42` for all random operations
- Environment variables for paths: `PS2_DATA`, `CC_ARTIFACTS`
- Print statements for progress logging in training scripts
- JSON for metrics/metadata storage
