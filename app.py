"""
app.py

Streamlit interactive dashboard for Customer Survival Analysis & Churn Prediction.
Enables end-users to input custom customer parameters, retrieve real-time churn risk prediction,
view survival curves, explore data insights, and inspect model performance details.
"""

import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st


# Page config
st.set_page_config(
    page_title="Customer Churn & Survival Analysis",
    page_icon="📊",
    layout="wide"
)

# Custom Style for clean margins and cards
st.markdown("""
<style>
    .kpi-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# Load resources safely
@st.cache_resource
def load_model():
    model_path = "models/best_churn_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None


@st.cache_data
def load_survival_milestones():
    csv_path = "data/survival_probability.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


model = load_model()
milestones_df = load_survival_milestones()

# Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["Home", "Customer Churn Prediction", "Survival Analysis", "EDA Insights", "Model Performance", "About Project"]
)

# Header
st.title("Customer Survival Analysis & Churn Prediction")
st.write("### Machine Learning based Customer Churn Risk & Survival Dashboard")
st.markdown("---")

# ==================================================
# PAGE 1: HOME PAGE
# ==================================================
if page == "Home":
    st.markdown("### Welcome to the Churn & Survival Dashboard")
    st.write(
        "This platform provides tools to predict customer churn risk using machine learning, "
        "and analyze customer retention trajectories using survival analysis. Use the sidebar to navigate "
        "between different tools."
    )
    
    st.markdown("#### Key Dashboard KPIs")
    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)
    
    with col1:
        st.metric(label="Total Customers Analyzed", value="7,043")
    with col2:
        st.metric(label="Overall Churn Rate", value="26.45%")
    with col3:
        st.metric(label="Best Model Implemented", value="Tuned Random Forest")
    with col4:
        st.metric(label="Model Recall (Sensitivity)", value="75.5%")
    with col5:
        st.metric(label="Model F1 Score", value="63.2%")
    with col6:
        st.metric(label="Model ROC-AUC", value="83.8%")
        
    st.markdown("---")
    st.info(
        "**Core Objectives:**\n"
        "- Identify customer segments most prone to churn using exploratory analysis.\n"
        "- Classify individual customer risk levels dynamically via a Tuned Random Forest Classifier.\n"
        "- Plot survival likelihoods over time via Kaplan-Meier curve approximations to optimize customer lifetime values."
    )

# ==================================================
# PAGE 2: CUSTOMER CHURN PREDICTION
# ==================================================
elif page == "Customer Churn Prediction":
    st.markdown("### Live Customer Churn Risk Prediction")
    st.write("Fill in the customer information below to predict churn probability and risk level.")
    
    if model is None:
        st.error("Error: The trained model `models/best_churn_model.pkl` is missing. Please run `python src/model_tuning.py` first.")
    else:
        # Form
        with st.form("churn_prediction_form"):
            col1, col2, col3 = st.columns(3)
            col4, col5, col6 = st.columns(3)
            
            with col1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior_citizen = st.selectbox("Senior Citizen (1=Yes, 0=No)", [0, 1])
                partner = st.selectbox("Partner (Married/Living with Partner)", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                
            with col2:
                tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12, step=1)
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"])
                
            with col3:
                online_security = st.selectbox("Online Security Service", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup Service", ["No", "Yes", "No internet service"])
                device_protection = st.selectbox("Device Protection Service", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support Service", ["No", "Yes", "No internet service"])
                
            with col4:
                streaming_tv = st.selectbox("Streaming TV Service", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies Service", ["No", "Yes", "No internet service"])
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                
            with col5:
                payment_method = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
                ])
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.05)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=780.0, step=0.05)

            submitted = st.form_submit_button("Predict Churn Risk")
            
        if submitted:
            # Build DataFrame
            input_df = pd.DataFrame([{
                'gender': gender,
                'SeniorCitizen': senior_citizen,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': tenure,
                'PhoneService': phone_service,
                'MultipleLines': multiple_lines,
                'InternetService': internet_service,
                'OnlineSecurity': online_security,
                'OnlineBackup': online_backup,
                'DeviceProtection': device_protection,
                'TechSupport': tech_support,
                'StreamingTV': streaming_tv,
                'StreamingMovies': streaming_movies,
                'Contract': contract,
                'PaperlessBilling': paperless_billing,
                'PaymentMethod': payment_method,
                'MonthlyCharges': monthly_charges,
                'TotalCharges': total_charges
            }])
            
            # Predict
            pred = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            churn_probability = probs[1]
            
            # Display results
            st.markdown("---")
            st.write("### Prediction Results")
            
            col_res1, col_res2 = st.columns(2)
            
            with col_res1:
                st.metric(label="Churn Probability", value=f"{churn_probability * 100:.1f}%")
                st.progress(float(churn_probability))
                
            with col_res2:
                # Risk level categorization
                if churn_probability < 0.30:
                    risk_lvl = "Low Risk"
                    st.success(f"**Customer Risk Level: {risk_lvl}**")
                    recommendation = "Customer currently shows relatively low churn risk. Continue normal engagement."
                elif churn_probability <= 0.60:
                    risk_lvl = "Medium Risk"
                    st.warning(f"**Customer Risk Level: {risk_lvl}**")
                    recommendation = "Customer shows moderate churn risk. Consider targeted engagement or loyalty benefits."
                else:
                    risk_lvl = "High Risk"
                    st.error(f"**Customer Risk Level: {risk_lvl}**")
                    recommendation = "Customer shows high churn risk. Consider proactive retention offers, contract incentives, or support outreach."
                
                st.write(f"**Retention Recommendation:**\n*{recommendation}*")
                st.caption("Note: These automated recommendations are decision support guidelines and do not guarantee retention.")

# ==================================================
# PAGE 3: SURVIVAL ANALYSIS PAGE
# ==================================================
elif page == "Survival Analysis":
    st.markdown("### Kaplan-Meier Customer Survival Analysis")
    st.write(
        "Survival analysis allows us to estimate the likelihood of a customer remaining with the company "
        "as a function of time (tenure)."
    )
    
    st.info(
        "**Important Methodology Note:**\n"
        "- This analysis represents a survival-analysis approximation on a cross-sectional snapshot dataset.\n"
        "- **Event**: Churn (customer canceled service).\n"
        "- **Duration**: Tenure (how many months the customer has been with the company).\n"
        "- **Survival Probability**: The likelihood that a customer remains active (has not churned) up to that month."
    )
    
    tab1, tab2 = st.tabs(["Survival Curves", "Milestone Probabilities"])
    
    with tab1:
        st.markdown("#### Segmented Survival Curves")
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            st.write("**Overall Customer Retention Curve**")
            if os.path.exists("plots/kaplan_meier_overall.png"):
                st.image("plots/kaplan_meier_overall.png", use_container_width=True)
            else:
                st.warning("Overall KM plot not found under plots/. Make sure to run `python src/survival_analysis.py`.")
                
            st.write("**Survival by Internet Service Type**")
            if os.path.exists("plots/kaplan_meier_internet_service.png"):
                st.image("plots/kaplan_meier_internet_service.png", use_container_width=True)
            else:
                st.warning("Internet service KM plot not found under plots/.")
                
        with col_img2:
            st.write("**Survival by Contract Type**")
            if os.path.exists("plots/kaplan_meier_contract.png"):
                st.image("plots/kaplan_meier_contract.png", use_container_width=True)
            else:
                st.warning("Contract KM plot not found under plots/.")
                
            st.write("**Survival by Monthly Charges Tier**")
            if os.path.exists("plots/kaplan_meier_monthly_charges.png"):
                st.image("plots/kaplan_meier_monthly_charges.png", use_container_width=True)
            else:
                st.warning("Monthly charges KM plot not found under plots/.")
                
    with tab2:
        st.markdown("#### Survival Probability Milestone Table")
        if milestones_df is not None:
            # Format display
            display_df = milestones_df.copy()
            display_df['Overall Survival Probability'] = display_df['Overall Survival Probability'].apply(lambda x: f"{x*100:.1f}%")
            st.dataframe(display_df, use_container_width=True)
        else:
            st.warning("Milestones CSV table not found at `data/survival_probability.csv`. Run `python src/survival_analysis.py` to generate it.")

# ==================================================
# PAGE 4: EDA INSIGHTS PAGE
# ==================================================
elif page == "EDA Insights":
    st.markdown("### Key Insights from Exploratory Data Analysis (EDA)")
    
    st.write(
        "Based on our initial data analysis, here are the most critical factors influencing customer retention:"
    )
    
    insights = [
        "**Overall Churn Rate**: 26.45% of the customer base in this snapshot experienced churn.",
        "**Contract Type impact**: Month-to-month contracts trigger high churn (42.71% rate), while annual contracts (One/Two years) show strong customer retention.",
        "**Tenure cohort**: New customers are extremely vulnerable. 47.44% of customers with tenure under 1 year churn.",
        "**Monthly Charges cost influence**: Customers paying higher average charges ($74.44 average) churn more frequently than active customers ($61.27 average).",
        "**Internet Service**: Fiber optic subscribers show higher churn rates (41.89%) than DSL (18.96%) or No Internet users (7.40%), indicating pricing or service issues.",
        "**Payment Method**: Electronic check users churn at a high rate of 45.29% compared to automatic payment methods (~15-16%).",
        "**Tech Support & Online Security**: Customers without technical support (41.64% churn) or online security (41.77% churn) have a much higher likelihood of leaving."
    ]
    
    for i in insights:
        st.write(f"- {i}")
        
    st.markdown("---")
    st.markdown("#### Visual EDA Relationships")
    col_e1, col_e2 = st.columns(2)
    
    with col_e1:
        if os.path.exists("plots/churn_distribution.png"):
            st.image("plots/churn_distribution.png", caption="Churn target distribution", use_container_width=True)
        if os.path.exists("plots/contract_vs_churn.png"):
            st.image("plots/contract_vs_churn.png", caption="Contract type vs Churn", use_container_width=True)
            
    with col_e2:
        if os.path.exists("plots/correlation_heatmap.png"):
            st.image("plots/correlation_heatmap.png", caption="Correlation heatmap for numerical columns", use_container_width=True)
        if os.path.exists("plots/paymentmethod_vs_churn.png"):
            st.image("plots/paymentmethod_vs_churn.png", caption="Payment method vs Churn", use_container_width=True)

# ==================================================
# PAGE 5: MODEL PERFORMANCE PAGE
# ==================================================
elif page == "Model Performance":
    st.markdown("### Machine Learning Model Evaluation & Comparisons")
    
    st.markdown("#### Comparative Evaluation Table")
    # Metric comparison table from results
    comp_df = pd.DataFrame([
        {"Model": "Original Logistic Regression", "Accuracy": "80.3%", "Precision": "66.1%", "Recall": "52.4%", "F1 Score": "58.5%", "ROC-AUC": "0.840"},
        {"Model": "Original Random Forest", "Accuracy": "78.6%", "Precision": "62.9%", "Recall": "47.0%", "F1 Score": "53.8%", "ROC-AUC": "0.815"},
        {"Model": "KNN Baseline", "Accuracy": "75.9%", "Precision": "55.1%", "Recall": "49.2%", "F1 Score": "52.0%", "ROC-AUC": "0.772"},
        {"Model": "Balanced Logistic Regression", "Accuracy": "74.0%", "Precision": "50.6%", "Recall": "77.7%", "F1 Score": "61.3%", "ROC-AUC": "0.840"},
        {"Model": "Tuned Logistic Regression", "Accuracy": "74.0%", "Precision": "50.6%", "Recall": "77.7%", "F1 Score": "61.3%", "ROC-AUC": "0.840"},
        {"Model": "Tuned Random Forest (Selected)", "Accuracy": "76.7%", "Precision": "54.4%", "Recall": "75.5%", "F1 Score": "63.2%", "ROC-AUC": "0.838"},
        {"Model": "Tuned Decision Tree", "Accuracy": "74.2%", "Precision": "50.8%", "Recall": "78.2%", "F1 Score": "61.6%", "ROC-AUC": "0.809"}
    ])
    st.dataframe(comp_df, use_container_width=True)
    
    st.markdown("---")
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        st.markdown("#### Why Tuned Random Forest?")
        st.write(
            "1. **F1-Score Maximization**: Reaches the highest F1 Score (**63.2%**), offering the best balance.\n"
            "2. **Strong Recall (75.5%)**: Correctly identifies 3 out of 4 churning customers, making it highly useful for customer outreach.\n"
            "3. **High Discriminative Ability**: ROC-AUC of **0.838** guarantees good risk separation.\n"
            "4. **Precision Balance (54.4%)**: Avoids excessive false positive outreach compared to tuned Decision Tree or Logistic Regression (both ~50% precision).\n"
            "5. **Nonlinear Capability**: Seamlessly captures interactions between customer variables (e.g. how contract type interact with tenure)."
        )
        
        st.markdown("#### Key Churn Predictors (Feature Importance)")
        # Display horizontal importance bar chart
        importance_data = pd.DataFrame({
            'Feature': [
                'tenure', 'Contract: Month-to-month', 'TotalCharges', 'MonthlyCharges', 
                'Contract: Two year', 'OnlineSecurity: No', 'TechSupport: No', 'InternetService: Fiber optic'
            ],
            'Importance': [0.132, 0.111, 0.102, 0.074, 0.069, 0.058, 0.041, 0.039]
        })
        importance_data = importance_data.sort_values(by='Importance', ascending=True)
        
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(importance_data['Feature'], importance_data['Importance'], color='skyblue')
        ax.set_xlabel('Importance Weight')
        ax.set_title('Top 8 Random Forest Feature Importances')
        st.pyplot(fig)
        
    with col_p2:
        st.markdown("#### Model ROC Curves Comparison")
        if os.path.exists("plots/tuned_models_roc_curve.png"):
            st.image("plots/tuned_models_roc_curve.png", use_container_width=True)
        else:
            st.warning("Tuned ROC comparison curve not found under plots/.")
            
        st.markdown("#### Tuned Random Forest Confusion Matrix")
        if os.path.exists("plots/tuned_random_forest_confusion_matrix.png"):
            st.image("plots/tuned_random_forest_confusion_matrix.png", use_container_width=True)
        else:
            st.warning("Random Forest Confusion Matrix not found under plots/.")

# ==================================================
# PAGE 6: ABOUT PROJECT PAGE
# ==================================================
elif page == "About Project":
    st.markdown("### About the Churn & Survival Analysis Project")
    st.write(
        "This project showcases a complete end-to-end machine learning and survival analysis workflow "
        "for customer retention modeling."
    )
    
    st.markdown("#### Project Pipeline Phases")
    with st.expander("1. Project Setup & Data Loading"):
        st.write("Loaded raw customer dataset snapshot containing demographics, services, pricing, and active status.")
        
    with st.expander("2. Data Preprocessing & Cleaning"):
        st.write("Converted numeric totals, imputed blank entries (tenure=0), encoded binary targets, and removed unique identifier columns.")
        
    with st.expander("3. Exploratory Data Analysis (EDA)"):
        st.write("Explored data distributions, analyzed bivariate relationships with Churn, and saved key correlation heatmaps.")
        
    with st.expander("4. Model Comparison & Tuning"):
        st.write("Cross-validated and tuned Logistic Regression, Decision Tree, Random Forest, and KNN to resolve class imbalance (balanced weights) and maximize F1 Score.")
        
    with st.expander("5. Customer Survival Analysis"):
        st.write("Modeled customer retention likelihood over time using Kaplan-Meier curves and calculated milestone probabilities.")
        
    with st.expander("6. Dashboard Deployment"):
        st.write("Deployed an interactive user interface using Streamlit to perform predictions and visualize insights.")
        
    st.markdown("#### Technologies Used")
    st.write(
        "- **Programming**: Python\n"
        "- **Data Science**: Pandas, NumPy\n"
        "- **Visualization**: Matplotlib, Seaborn\n"
        "- **Machine Learning**: Scikit-learn, Joblib\n"
        "- **Survival Modeling**: Lifelines\n"
        "- **Dashboard Development**: Streamlit"
    )
