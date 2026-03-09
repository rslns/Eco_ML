import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import io

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

from green_ai_engine import preprocess_data, train_models, calculate_green_score

# ------------------ PAGE SETUP ------------------
st.set_page_config(page_title="🌱 EcoML", layout="wide")

# ------------------ CUSTOM THEME ------------------
st.markdown(
    """
    <style>
    /* Keep background */
    .stApp { background-color: #e8f5e9; }

    /* Title & tagline with Comic Sans */
    .title { 
        font-family: 'Comic Sans MS', cursive, sans-serif; 
        color: #2e7d32; 
        font-size: 60px; 
        font-weight: 700; 
        text-align: center; 
    }
    .tagline { 
        font-family: 'Comic Sans MS', cursive, sans-serif; 
        color: #2e7d32; 
        font-size: 28px; 
        font-weight: 500; 
        text-align: center; 
    }

    /* Other elements */
    .stButton>button { background-color:#2e7d32; color:white; font-weight:bold; }
    .stMetric-label { color:#2e7d32; font-weight:bold; }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------ TITLE & TAGLINE ------------------
st.markdown("<div class='title'>🌱 EcoML♻️</div>", unsafe_allow_html=True)
st.markdown("<div class='tagline'>Smart, Sustainable Machine Learning</div>",
            unsafe_allow_html=True)
# ================= SIDEBAR =================
st.sidebar.header("Configuration")

uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

accuracy_weight = st.sidebar.slider("Accuracy Weight", 0.0, 1.0, 0.5)
time_weight = st.sidebar.slider("Training Time Weight", 0.0, 1.0, 0.3)
carbon_weight = st.sidebar.slider("Carbon Weight", 0.0, 1.0, 0.2)
threshold = st.sidebar.slider("Minimum Performance Threshold", 0.0, 1.0, 0.0)

# ================= MAIN =================
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(data.head())
    target_column = st.selectbox("Select Target Column", data.columns)

    if st.button("Run Green AI Analysis"):
        X_train, X_test, y_train, y_test, problem_type = preprocess_data(
            data, target_column)
        results = train_models(X_train, X_test, y_train, y_test, problem_type)
        results = results[results["Performance"] >= threshold]

        if results.empty:
            st.error("No models satisfy threshold.")
        else:
            final_results = calculate_green_score(
                results, accuracy_weight, time_weight, carbon_weight)
            tabs = st.tabs(["📊 Performance", "⚡ Energy", "🧠 Recommendation"])

            # ================= PERFORMANCE TAB =================
            with tabs[0]:
                st.dataframe(final_results[["Model Name", "Performance"]])
                fig, ax = plt.subplots()
                ax.bar(final_results["Model Name"],
                       final_results["Performance"], color="#2e7d32", alpha=0.7)
                ax.set_ylabel("Performance")
                ax.set_ylim(0, 1)
                st.pyplot(fig)

            # ================= ENERGY TAB =================
            with tabs[1]:
                st.dataframe(
                    final_results[["Model Name", "Training Time", "Carbon Emission (kg CO2)"]])
                fig2, ax2 = plt.subplots()
                ax2.bar(
                    final_results["Model Name"], final_results["Carbon Emission (kg CO2)"], color="#81c784", alpha=0.7)
                ax2.set_ylabel("Carbon Emission (kg CO2)")
                st.pyplot(fig2)

            # ================= RECOMMENDATION TAB =================
            with tabs[2]:
                best_model = final_results.iloc[0]
                st.success(f"🏆 Recommended Model: {best_model['Model Name']}")
                st.write(f"""
                Performance: {best_model['Performance']:.4f}  
                Training Time: {best_model['Training Time']:.4f} sec  
                Carbon Emission: {best_model['Carbon Emission (kg CO2)']:.6f} kg CO2  
                Green Score: {best_model['Green Score']:.4f}
                """)

                # Download Best Model
                model_buffer = io.BytesIO()
                joblib.dump(best_model["Model Object"], model_buffer)
                model_buffer.seek(0)
                st.download_button("📥 Download Best Model (.pkl)",
                                   model_buffer, file_name="best_model.pkl")

                # Generate PDF Report
                def generate_pdf(df, best_model):
                    buffer = io.BytesIO()
                    doc = SimpleDocTemplate(buffer)
                    elements = []
                    styles = getSampleStyleSheet()
                    elements.append(
                        Paragraph("🌱 Green AI Analysis Report", styles["Title"]))
                    elements.append(Spacer(1, 0.3 * inch))

                    data_table = [["Model", "Performance", "Time", "Carbon"]]
                    for _, row in df.iterrows():
                        data_table.append([
                            row["Model Name"],
                            f"{row['Performance']:.4f}",
                            f"{row['Training Time']:.4f}",
                            f"{row['Carbon Emission (kg CO2)']:.6f}"
                        ])
                    table = Table(data_table)
                    elements.append(table)

                    elements.append(Spacer(1, 0.5 * inch))
                    elements.append(Paragraph(
                        f"Recommended Model: {best_model['Model Name']}", styles["Heading2"]))
                    doc.build(elements)
                    buffer.seek(0)
                    return buffer

                pdf_buffer = generate_pdf(final_results, best_model)
                st.download_button("📄 Download Full Report (PDF)",
                                   pdf_buffer, file_name="Green_AI_Report.pdf")

else:
    st.info("Upload a dataset to begin.")
