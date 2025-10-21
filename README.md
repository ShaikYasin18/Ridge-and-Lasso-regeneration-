# Regularized Regression Predictor (Streamlit)

A Streamlit app that predicts the California Housing median value using Lasso or Ridge regression with scaling and optional cross-validated α.

## Quickstart

```bash
# 1) Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the app
streamlit run app.py



---

# 4) UX, validation, and best practices (quick notes)

- **Responsive layout:** columns for concise input grouping; metric + chart in a wide container.  
- **Input validation:** Streamlit `number_input` bounds + server-side clamping (defensive).  
- **Caching:** Training (CV) cached via `st.cache_resource` for snappy UX.  
- **Explainability:** Linear contribution = `coef * standardized_value` shown in a bar chart + table.  
- **Accessibility:** clear labels, tooltips, and help text on controls.  
- **Theoretical alignment:** L1 vs L2 behavior and need for scaling align with your tutorial. :contentReference[oaicite:6]{index=6}

---

## Brief how-to for users

Open the app, select a model and regularization mode, key in the eight feature values (income, rooms, bedrooms, population, occupancy, age, latitude, longitude), then press **Predict**. You’ll see the predicted median house value and a chart showing which features pushed the prediction up or down.

---

If you’d like, I can extend this with:
- persistent model artifacts (`joblib`) and a “download prediction as CSV” button,
- SHAP plots for richer explanations,
- additional models (Elastic Net, Gradient Boosting) and a model comparison dashboard.

