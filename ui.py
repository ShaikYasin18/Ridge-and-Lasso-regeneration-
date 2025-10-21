# ui.py
# ----------------------------
# All Streamlit UI components in one place to keep app.py tidy.
# ----------------------------

from typing import List, Tuple
import streamlit as st
import pandas as pd

def hero_header():
    st.markdown(
        """
        <div style="padding: 1.25rem; border-radius: 1rem; background: linear-gradient(135deg, #1f2937, #0f172a); color: #fff;">
          <h1 style="margin:0;">🏠 Regularized Regression Predictor</h1>
          <p style="opacity:0.9; margin:0.3rem 0 0 0;">
            Enter housing-related features to predict median house value using Lasso or Ridge regression.
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )

def sidebar_about():
    with st.sidebar:
        st.header("Model options")
        st.caption(
            "Lasso (L1) shrinks coefficients and can set some to zero (feature selection). "
            "Ridge (L2) shrinks coefficients but keeps all features—great for multicollinearity."
        )

        st.markdown(
            """
            **Tips**  
            • Use *Auto (CV)* to let the app pick a good α.  
            • Try *Manual* to see how α affects shrinkage and predictions.  
            """
        )

def _clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))

def feature_form(meta: dict, features: List[str]) -> Tuple[str, str, float, pd.DataFrame]:
    """Render the input form and model selectors. Returns (model_choice, reg_mode, alpha_val, X_df)."""
    st.session_state["form_submitted"] = False

    with st.form("feature_form", clear_on_submit=False):
        # --- Top selectors ---
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            model_choice = st.selectbox("Model", ["Lasso", "Ridge"], help="Choose the regularization type.")
        with c2:
            reg_mode = st.selectbox("Regularization", ["Auto (CV)", "Manual"], help="Auto uses cross-validation to pick α.")
        with c3:
            alpha_value = st.slider(
                "α (Manual only)",
                min_value=0.0001,
                max_value=10.0,
                value=1.0,
                step=0.0001,
                help="Regularization strength; higher means stronger shrinkage.",
                disabled=(reg_mode == "Auto (CV)")
            )

        st.markdown("### Feature Inputs")
        cA, cB, cC, cD = st.columns(4)
        defaults = meta["defaults"]
        ranges = meta["ranges"]

        with cA:
            MedInc = st.number_input(
                "Median Income (10k USD)", min_value=0.5, max_value=15.0,
                value=float(defaults["MedInc"]), step=0.1,
                help="Typical range ≈ 0.5–12.0"
            )
            HouseAge = st.number_input(
                "House Age (years)", min_value=1.0, max_value=100.0,
                value=float(defaults["HouseAge"]), step=1.0
            )

        with cB:
            AveRooms = st.number_input(
                "Avg Rooms", min_value=0.5, max_value=15.0,
                value=float(defaults["AveRooms"]), step=0.1
            )
            AveBedrms = st.number_input(
                "Avg Bedrooms", min_value=0.3, max_value=6.0,
                value=float(defaults["AveBedrms"]), step=0.1
            )

        with cC:
            Population = st.number_input(
                "Population", min_value=1.0, max_value=10000.0,
                value=float(defaults["Population"]), step=1.0
            )
            AveOccup = st.number_input(
                "Avg Occupancy", min_value=0.5, max_value=20.0,
                value=float(defaults["AveOccup"]), step=0.1
            )

        with cD:
            Latitude = st.number_input(
                "Latitude", min_value=32.0, max_value=42.0,
                value=float(defaults["Latitude"]), step=0.01
            )
            Longitude = st.number_input(
                "Longitude", min_value=-125.0, max_value=-114.0,
                value=float(defaults["Longitude"]), step=0.01
            )

        # --- Validation: clamp to reasonable ranges to avoid model blowups ---
        # (The number_input already constrains, but this is a second safety net)
        values = {
            "MedInc": _clamp(MedInc, *ranges["MedInc"]),
            "HouseAge": _clamp(HouseAge, *ranges["HouseAge"]),
            "AveRooms": _clamp(AveRooms, *ranges["AveRooms"]),
            "AveBedrms": _clamp(AveBedrms, *ranges["AveBedrms"]),
            "Population": _clamp(Population, *ranges["Population"]),
            "AveOccup": _clamp(AveOccup, *ranges["AveOccup"]),
            "Latitude": _clamp(Latitude, *ranges["Latitude"]),
            "Longitude": _clamp(Longitude, *ranges["Longitude"]),
        }

        submitted = st.form_submit_button("Predict", use_container_width=True)
        if submitted:
            st.session_state["form_submitted"] = True

    X_user_df = pd.DataFrame([values], columns=features)
    return model_choice, reg_mode, float(alpha_value), X_user_df

def results_card(y_pred: float):
    st.markdown("---")
    c1, c2 = st.columns([1, 2])

    # Convert to USD (dataset is in hundreds of thousands)
    usd_value = y_pred * 100_000

    with c1:
        st.metric(
            label="Predicted Median House Value",
            value=f" {y_pred:,.3f}=${usd_value:,.0f}",  # e.g., $235,000
            help="Value shown in US dollars."
        )
    with c2:
        st.info(
            "Note: This value is calculated from the model prediction "
            "and scaled to actual US dollars."
        )


def contrib_chart(contrib_df):
    st.subheader("Feature Contributions")
    st.bar_chart(contrib_df.set_index("feature")["contribution"])
    with st.expander("See contribution table"):
        st.dataframe(contrib_df, use_container_width=True)
