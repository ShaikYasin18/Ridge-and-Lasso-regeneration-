# app.py
import streamlit as st
from models import get_models, predict_with_contrib
from ui import sidebar_about, hero_header, feature_form, results_card, contrib_chart
from utils import load_metadata

# ---------- Page / theme ----------
st.set_page_config(
    page_title="Regularized Regression Predictor",
    page_icon="🏠",
    layout="wide"
)

# Inject custom CSS animations
with open("animations.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Page fade-in effect
st.markdown('<div class="page-transition">', unsafe_allow_html=True)

# ---------- Header / About ----------
hero_header()
sidebar_about()

# ---------- Load models ----------
meta = load_metadata()
with st.spinner('<div class="liquid-loader">Loading models...</div>'):
    registry = get_models()

# ---------- Input Form ----------
with st.container():
    st.subheader("Provide Inputs")
    model_choice, reg_mode, alpha_value, X_user_df = feature_form(meta, registry["features"])

submitted = st.session_state.get("form_submitted", False)
if submitted:
    try:
        y_pred, contrib = predict_with_contrib(
            registry, model_choice, reg_mode, alpha_value, X_user_df
        )

        # Success micro-pulse animation
        st.markdown('<div class="success-pulse">✅</div>', unsafe_allow_html=True)

        results_card(y_pred)
        contrib_chart(contrib)

        st.success("Prediction complete.")
    except Exception as ex:
        st.error(f"Could not generate prediction: {ex}")

# Close page transition container
st.markdown('</div>', unsafe_allow_html=True)
