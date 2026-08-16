# Customer Survival Analysis & Churn Prediction Using Machine Learning

A Machine Learning based application that predicts customer churn probability and analyzes customer retention using survival analysis. The project compares multiple classification algorithms, handles class imbalance, performs model tuning, applies Kaplan-Meier survival analysis, and provides an interactive Streamlit dashboard.

---

## 1. Project Objective

The primary objective of this project is to identify customers who are likely to churn (cancel service) and to understand customer retention patterns over time. 

The system provides:
*   **Churn Prediction**: Binary classification identifying whether a customer is at high risk of churning.
*   **Churn Probability**: Continuous probability score indicating the likelihood of customer attrition.
*   **Customer Risk Level**: Categorization into Low, Medium, and High risk bands.
*   **Survival Probability Analysis**: Over-time curves estimating customer retention likelihood across milestones.
*   **Retention Recommendations**: Automated business strategies and engagement ideas tailored to customer risk profiles.

---

## 2. Dataset

The project utilizes the **IBM Telco Customer Churn Dataset**, which contains **7,043 customer records** with the following information:
*   **Demographics**: Gender, Senior Citizen status, Partner status, and Dependents.
*   **Services**: Phone service, multiple lines, internet type, and add-ons (Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, and Streaming Movies).
*   **Account Details**: Contract type, Paperless Billing, Payment Method, and Churn status.
*   **Billing/Tenure Metrics**:
    *   `tenure`: Number of months the customer has stayed with the company.
    *   `MonthlyCharges`: The amount billed to the customer monthly.
    *   `TotalCharges`: The total amount billed to the customer.

---

## 3. Technologies Used

| Technology | Purpose |
| :--- | :--- |
| **Python** | Primary programming language used for script execution. |
| **Pandas** | Data manipulation, loading, cleaning, aggregation, and grouping. |
| **NumPy** | Numerical computations and vector array processes. |
| **Matplotlib** | Baseline plotting engine for custom data visualizations. |
| **Seaborn** | High-level statistical visualization layer for heatmaps and count plots. |
| **Scikit-learn** | Machine learning preprocessing, pipeline assembly, metric calculations, and classifiers. |
| **Lifelines** | Survival analysis library containing the Kaplan-Meier Fitter class. |
| **Streamlit** | Interactive front-end web dashboard creation and deployment. |
| **Joblib** | Serialization and loading of the final trained preprocessing & model pipeline. |

---

## 4. Project Workflow

```mermaid
graph TD
    A[IBM Churn Dataset] --> B[Data Cleaning & Null Handling]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Preparation & Identification]
    D --> E[Train/Test Split]
    E --> F[Multiple ML Models Baseline training]
    F --> G[Model Evaluation Comparison]
    G --> H[GridSearchCV Hyperparameter Tuning]
    H --> I[Final Tuned Random Forest Model]
    I --> J[Kaplan-Meier Survival Analysis]
    J --> K[Interactive Streamlit Dashboard]
```

---

## 5. Data Preprocessing

To ensure maximum model performance and prevent data leakage, the following preprocessing steps are executed:
*   **Missing Value Handling**: Replaced empty strings in `TotalCharges` (representing new customers with `tenure = 0`) with `NaN`, which are imputed dynamically using median values within the pipeline.
*   **Type Conversion**: Converted `TotalCharges` to float numerical data type.
*   **Duplicate Removal**: Checked for and dropped duplicate records in the feature set.
*   **Target Encoding**: Mapped target labels (`Yes` -> 1, `No` -> 0).
*   **Identifier Drop**: Dropped `customerID` as it does not possess generalizable predictive power.
*   **Pipeline Transformations**:
    *   *Numerical Columns*: Imputed missing values with median values and scaled via `StandardScaler`.
    *   *Categorical Columns*: Imputed missing values with the most frequent categories and encoded using `OneHotEncoder(handle_unknown='ignore')`.
*   **Leakage Prevention**: The preprocessor is fitted **only on the training split** (`X_train`) and applied to the test split (`X_test`) purely via transform operations.

---

## 6. Exploratory Data Analysis (EDA) Findings

The major findings extracted during EDA are:
*   **Overall Churn Rate**: **26.45%** of the customer database experienced churn.
*   **Contract Type**: Month-to-month contracts are **associated with higher churn** (42.71% churn rate) compared to annual contracts (One-Year: 11.27%, Two-Year: 2.83%).
*   **Tenure**: Short-tenure customers **show higher observed churn**, particularly in the 0-12 months bracket (47.44% churn rate).
*   **Pricing Tiers**: Higher monthly charge groups **show lower observed survival** over time compared to low monthly charges.
*   **Internet Service**: Fiber optic subscribers **show higher observed churn** (41.89% churn rate) compared to DSL (18.96%) and No Internet (7.40%).
*   **Add-On Services**: Customers without online security (41.77% churn rate) or technical support (41.64% churn rate) **show higher observed churn**.

---

## 7. Machine Learning Models & Tuning

We compared four classification models:
1.  **Logistic Regression**
2.  **Decision Tree**
3.  **Random Forest**
4.  **K-Nearest Neighbors (KNN)**

To resolve the class imbalance (~73.5% active vs. ~26.5% churned), we integrated `class_weight='balanced'` in our classifiers and tuned hyperparameter grids via 5-fold cross-validation (`GridSearchCV`) optimizing for **F1 Score**.

### Model Performance Comparison (Stratified Test Split)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Original Logistic Regression | 0.803 | 0.661 | 0.524 | 0.585 | 0.840 |
| Original Random Forest | 0.786 | 0.629 | 0.470 | 0.538 | 0.815 |
| KNN Baseline | 0.759 | 0.551 | 0.492 | 0.520 | 0.772 |
| Balanced Logistic Regression | 0.740 | 0.506 | 0.777 | 0.613 | 0.840 |
| Tuned Logistic Regression | 0.740 | 0.506 | 0.777 | 0.613 | 0.840 |
| **Tuned Random Forest (Selected)** | **0.767** | **0.544** | **0.755** | **0.632** | **0.838** |
| Tuned Decision Tree | 0.742 | 0.508 | 0.782 | 0.616 | 0.809 |

---

## 8. Final Model Selection

*   **Selected Model**: **Tuned Random Forest**
*   **Performance Metrics**:
    *   **Accuracy**: `76.7%`
    *   **Precision**: `54.4%`
    *   **Recall**: `75.5%`
    *   **F1 Score**: `63.2%`
    *   **ROC-AUC**: `83.8%`
*   **Selection Rationale**: Tuned Random Forest yields the highest overall F1 Score (63.2%) while maintaining a very high Recall (75.5%). This provides a commercially viable balance between identifying customers at risk of churn and limiting false positive outreach costs.

---

## 9. Feature Importance

The top predictive features for our final model are:
1.  `tenure`
2.  `Contract_Month-to-month`
3.  `TotalCharges`
4.  `MonthlyCharges`
5.  `Contract_Two year`
6.  `OnlineSecurity_No`
7.  `TechSupport_No`
8.  `InternetService_Fiber optic`

*Note: Feature importances reflect the predictive weight of these variables in our model, not a causal relationship.*

---

## 10. Survival Analysis (Kaplan-Meier)

We applied Kaplan-Meier survival curves using:
*   **Duration**: Customer tenure in months (`tenure`).
*   **Event**: Customer Churn (`Churn = 1`).

### Overall Retention Probability Milestones

*   **6 Months**: 88.6%
*   **12 Months**: 84.5%
*   **24 Months**: 79.0%
*   **36 Months**: 75.0%
*   **48 Months**: 71.0%
*   **60 Months**: 66.5%
*   **72 Months**: 59.4%

### Contract-Level Survival Probabilities

*   **Month-to-month**: 70.5% at 12 months, dropping to 39.8% at 48 months.
*   **One-year**: 99.1% at 12 months, dropping to 91.7% at 48 months.
*   **Two-year**: ~100% during the first two years, dropping only to 99.6% at 48 months.

*Note: The dataset represents a cross-sectional customer snapshot and does not contain exact churn dates or longitudinal follow-up. Thus, the survival analysis serves as a practical retention approximation.*

---

## 11. Streamlit Application Pages

The interactive dashboard deployed via Streamlit contains:
1.  **Home**: Metric KPI cards summarizing database properties and model performance metrics.
2.  **Customer Churn Prediction**: Form allowing input of customer demographics and billing stats. Returns binary prediction, probability, risk categorization, and recommendations.
    *   *Low Risk (<30% probability)*: "Customer currently shows relatively low churn risk. Continue normal engagement."
    *   *Medium Risk (30–60% probability)*: "Customer shows moderate churn risk. Consider targeted engagement or loyalty benefits."
    *   *High Risk (>60% probability)*: "Customer shows high churn risk. Consider proactive retention offers, contract incentives, or support outreach."
3.  **Survival Analysis**: Renders saved Kaplan-Meier comparison plots and milestone tables.
4.  **EDA Insights**: Outlines target relationships and plots relevant billing/demographic correlations.
5.  **Model Performance**: Displays ROC curve comparison charts, feature importances, and model diagnostics.
6.  **About Project**: Technical pipeline documentation.

---

## 12. Project Structure

```text
Customer-Survival-Churn/
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw snapshot dataset
│   ├── cleaned_customer_churn.csv            # Cleaned training dataset
│   └── survival_probability.csv              # KM milestone probabilities
│
├── models/
│   └── best_churn_model.pkl                  # Serialized best model pipeline
│
├── plots/
│   ├── churn_distribution.png
│   ├── contract_vs_churn.png
│   ├── correlation_heatmap.png
│   ├── kaplan_meier_overall.png
│   ├── kaplan_meier_contract.png
│   ├── kaplan_meier_internet_service.png
│   ├── kaplan_meier_monthly_charges.png
│   ├── tuned_random_forest_confusion_matrix.png
│   └── tuned_models_roc_curve.png
│
├── notebooks/
│   ├── 01_data_loading.ipynb                 # Step 1: Loading & inspection
│   ├── 02_data_preprocessing.ipynb           # Step 2: Data cleaning
│   └── 03_eda.ipynb                          # Step 3: Exploratory charts
│
├── src/
│   ├── __init__.py                           # Module initializer
│   ├── train_models.py                       # Baseline model comparisons
│   ├── model_tuning.py                       # Tuning & hyperparameter grid search
│   └── survival_analysis.py                  # Kaplan-Meier modeling script
│
├── app.py                                    # Streamlit application
├── requirements.txt                          # Dependencies list
├── README.md                                 # Documentation
└── .gitignore                                # Git ignore file
```

---

## 13. How to Run

1.  **Install dependencies**:
    ```bash
    python -m pip install -r requirements.txt
    ```
2.  **Launch the Streamlit app**:
    ```bash
    python -m streamlit run app.py
    ```
3.  **Open in browser**:
    Navigate to [http://localhost:8501](http://localhost:8501)

---

## 14. Sample Prediction Scenarios

*   **Low Risk Scenario**:
    *   *Input*: Tenure: 60 months, Contract: Two year, Payment: Credit card, Monthly Charges: $35.00
    *   *Churn Probability*: **15.15%** (Low Risk)
*   **Medium Risk Scenario**:
    *   *Input*: Tenure: 8 months, Contract: Month-to-month, Service: DSL, Payment: Mailed check, Monthly Charges: $45.00
    *   *Churn Probability*: **45.40%** (Medium Risk)
*   **High Risk Scenario**:
    *   *Input*: Tenure: 1 month, Contract: Month-to-month, Service: Fiber Optic, Payment: Electronic check, Monthly Charges: $95.00
    *   *Churn Probability*: **94.84%** (High Risk)

---

## 15. Limitations

*   The dataset is a cross-sectional snapshot, not a longitudinal log with exact churn calendar dates.
*   Survival modeling uses tenure as duration and churn status as an event.
*   Predictions depend on features in this specific dataset; real-world variables may shift.
*   Feature importances reflect model correlations, not direct causal relationships.

---

## 16. Future Scope

*   Integrate real-time customer data streaming.
*   Include Customer Lifetime Value (CLV) predictions.
*   Deploy automated customer email/SMS retention triggers.
*   Explore advanced boosting architectures (XGBoost, LightGBM) to push recall boundaries.
*   Utilize SHAP/LIME for individual predictions explainability.
*   Host the Streamlit app online.
*   Integrate production SQL databases.
*   Set up model monitoring tools to evaluate drift.

---

## 17. License

License information can be added when the project is published.
