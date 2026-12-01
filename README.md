# 🚢 Titanic Survival Predictor — Interactive ML Web App (Streamlit)

An end-to-end deployed Machine Learning web application built with **Scikit-Learn**, **Joblib**, and **Streamlit**. Users can adjust passenger attributes (ticket class, sex, age, and fare) or select historical passenger presets to view real-time survival probability predictions, what-if comparisons across ticket classes, and the decision tree's exact rule path.

---

## 📁 Repository Structure

```text
titanic-survival-streamlit-app/
├── app.py                              # Main Streamlit interactive web application
├── model.joblib                        # Pre-trained Scikit-Learn DecisionTreeClassifier (max_depth=4)
├── model_metadata.json                 # Model evaluation metrics, feature importances & schema metadata
├── train_model.py                      # Reproducible script to retrain & export model.joblib
├── notebooks/
│   └── model_export_pipeline.ipynb     # Jupyter/Colab notebook showing model training & joblib.dump()
├── tests/
│   └── test_app_logic.py               # Automated unit tests for model loading, validation & predictions
├── .streamlit/
│   └── config.toml                     # Custom visual theme & Streamlit server settings
├── requirements.txt                    # Python package dependencies for Streamlit Community Cloud
├── .gitignore                          # Standard Python/Streamlit ignore rules
└── README.md                           # Documentation & step-by-step cloud deployment guide
```

---

## ✨ Key Features
* **Cached Model Loading (`@st.cache_resource`):** Loads `model.joblib` once at startup for instant slider/button responses.
* **Strict Feature Ordering & Validation:** Enforces `FEATURES = ["pclass", "sex", "age", "fare"]` and validates every user input with friendly error messages instead of raw tracebacks.
* **Interactive Controls & Historical Presets:** Includes `st.selectbox`, `st.radio`, and `st.slider` widgets plus one-click historical passenger profiles.
* **Explainable AI & What-If Analysis:** Displays the exact decision tree rules traversed for each prediction alongside a live bar chart comparing survival probability across 1st, 2nd, and 3rd class.
* **Self-Healing Fallback:** If `model.joblib` is ever missing, the app displays a friendly alert with a one-click button to regenerate it cleanly.

---

## 🚀 Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain and export `model.joblib`:**
   ```bash
   python train_model.py
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Free Deployment on Streamlit Community Cloud

1. Create a new **public** GitHub repository and push all files from this folder (`app.py`, `model.joblib`, `model_metadata.json`, `requirements.txt`, `.streamlit/config.toml`, etc.).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy!** Within 1–2 minutes your public web app URL will be live and mobile-ready.

---

## 📝 Disclaimer
*Educational Exercise:* This model was trained on historical 1912 RMS Titanic passenger data (`pclass`, `sex`, `age`, `fare`) for machine learning portfolio demonstration purposes and is not intended as real-world advice.
