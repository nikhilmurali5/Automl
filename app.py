import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import shap
import os
from dotenv import load_dotenv

# --- 1. INITIAL PAGE CONFIG (Must be first) ---
st.set_page_config(
    page_title="AutoML Guardian",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. ENVIRONMENT & IMPORTS ---
load_dotenv()
from groq import Groq
from core.controller import AutoMLController

# Check for API Key in Sidebar


# --- 3. UPDATED AI AUDITOR UTILITY ---
def get_ai_audit_report(results, file_name):
    """Generates a technical auditor's explanation of all dashboard sections."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "AI Audit offline: Missing API Key."

    client = Groq(api_key=api_key)

    status = "APPROVED" if results['is_valid'] else "REJECTED"
    # Format findings for the AI
    issues_list = "\n- ".join(results.get('issues', ['No reliability issues detected.']))
    top_features = ", ".join(results['feature_names'][:5])

    # Prompt focusing on cross-section analysis
    prompt = f"""
    You are the 'AutoML Guardian Technical Auditor'. Analyze the following dashboard data:

    [SECTION 1 & 2: CONTEXT]
    Dataset: {file_name}
    Model Pipeline: {results['model_name']}

    [SECTION 3: PERFORMANCE]
    Accuracy/Score: {results['score']:.4f}

    [SECTION 4 & 5: CRITIC & INSIGHTS]
    Critic Issues: {issues_list}
    Top Predictive Features: {top_features}

    [SECTION 6: FINAL DECISION]
    Final Status: {status}

    --- AUDIT REQUIREMENTS ---
    Provide a professional, structured technical explanation covering:
    1. DATASET & PIPELINE: What was analyzed and which model was selected?
    2. PERFORMANCE vs. CRITIC: Explain the score and why the Critic flagged the specific issues listed.
    3. INSIGHTS: Explain how the top features contributed to the final decision.
    4. JUSTIFICATION: Provide a final technical "why" for the {status} decision.

    STRICT RULES: Speak technically. Be concise. Do NOT mention internships or students.
    """

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a professional ML System Auditor."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"AI Audit failed to generate: {str(e)}"


# --- 4. DARK UI STYLING ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stMetric { 
        background-color: #161b22; 
        padding: 15px; 
        border-radius: 10px; 
        border: 1px solid #30363d; 
    }
    div.stButton > button {
        width: 100%;
        background-color: #238636;
        color: white;
        border-radius: 6px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


def main():
    # --- SIDEBAR ---
    with st.sidebar:
        st.header("Pipeline Configuration")
        uploaded_file = st.file_uploader("Upload CSV Dataset", type="csv")
        target_col = st.text_input("Target Column", placeholder="Leave empty to use last column")
        st.divider()
        run_pipeline = st.button("Run AutoML Pipeline")

    if uploaded_file is not None:
        st.header("Section 1: Dataset Overview")
        df_preview = pd.read_csv(uploaded_file)

        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", df_preview.shape[0])
        c2.metric("Columns", df_preview.shape[1])
        c3.metric("Memory", f"{df_preview.memory_usage(deep=True).sum() / 1e6:.2f} MB")

        st.subheader("Preview")
        st.dataframe(df_preview.head(10), use_container_width=True)

        if run_pipeline:
            uploaded_file.seek(0)
            st.header("Section 2: Pipeline Status")

            with st.spinner("Executing Guardian Pipeline..."):
                guardian = AutoMLController(uploaded_file, target_col if target_col else None)
                results = guardian.execute_pipeline()

            s1, s2, s3, s4 = st.columns(4)
            s1.success("Architect: OK")
            s2.success(f"Trainer: {results['model_name']}")

            if results['is_valid']:
                s3.success("Critic: Passed")
                s4.success("Controller: Approved")
            else:
                s3.warning("Critic: Issues Found")
                s4.error("Controller: Rejected")

            if results.get("retrain_note"):
                st.warning(f"🛡️ Guardian Action: {results['retrain_note']}")

            st.divider()
            st.header("Section 3: Model Performance")
            m1, m2 = st.columns(2)
            m1.metric("Score", f"{results['score']:.4f}")
            m2.metric("Model", results['model_name'])

            st.header("Section 4: Insights")
            g1, g2 = st.columns(2)

            with g1:
                st.subheader("Feature Importance")
                feat_df = pd.DataFrame({
                    "Feature": results["feature_names"],
                    "Importance": results["importances"]
                }).sort_values("Importance", ascending=True).tail(10)

                fig_imp = px.bar(feat_df, x="Importance", y="Feature", orientation="h",
                                 template="plotly_dark", color_discrete_sequence=['#238636'])
                st.plotly_chart(fig_imp, use_container_width=True)

            with g2:
                st.subheader("SHAP Summary")
                try:
                    shap_values, X_sample, f_names = results["trainer_ref"].get_shap_values(
                        results["X_transformed"], results["feature_names"]
                    )
                    plt.clf()
                    plt.rcParams.update({"text.color": "white", "axes.labelcolor": "white"})

                    if isinstance(shap_values, list):
                        display_shap = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                    else:
                        display_shap = shap_values

                    shap.summary_plot(display_shap, X_sample, feature_names=f_names, show=False)
                    fig = plt.gcf()
                    fig.patch.set_facecolor('#0e1117')
                    plt.gca().set_facecolor('#0e1117')
                    st.pyplot(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Visual Error: {str(e)}")

            st.divider()
            c_rep, c_dec = st.columns(2)
            with c_rep:
                st.header("Section 5: Critic Analysis")
                if results["is_valid"]:
                    st.success("Model passed all validation checks.")
                else:
                    for issue in results["issues"]:
                        st.error(issue)
            with c_dec:
                st.header("Section 6: Final Decision")
                if results["is_valid"]:
                    st.success("STATUS: Model Approved for Deployment")
                else:
                    st.error("STATUS: Model Rejected due to reliability concerns")

            # --- SECTION 7: THE FINAL AI AUDIT (The logic you requested) ---
            st.divider()
            st.header("Section 7: AI Auditor Report")
            with st.chat_message("assistant"):
                with st.spinner("Analyzing dashboard sections..."):
                    narrative = get_ai_audit_report(results, uploaded_file.name)
                    st.write(narrative)

    else:
        st.info("Upload a dataset to begin the Guardian audit.")


if __name__ == "__main__":
    main()