"""
model_tuning.py

Implements class imbalance handling, grid search hyperparameter tuning for
Logistic Regression, Random Forest, and Decision Tree, compares all baseline
vs. tuned models, saves the best overall pipeline, and performs feature importance analysis.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)


def load_and_clean_data(filepath: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv") -> pd.DataFrame:
    """
    Loads and cleans the dataset:
    - Converts TotalCharges to numeric (blank spaces coerced to NaN).
    - Removes duplicate rows.
    - Maps Churn Yes/No to 1/0.
    - Removes customerID.
    """
    df = pd.read_csv(filepath)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    df = df.drop_duplicates()
    return df


def build_preprocessor(numerical_features: list, categorical_features: list) -> ColumnTransformer:
    """
    Builds the ColumnTransformer for preprocessing.
    """
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, numerical_features),
        ('cat', cat_pipeline, categorical_features)
    ])
    
    return preprocessor


def main():
    # Directories setup
    os.makedirs("plots", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # 1. Check Class Imbalance
    df = load_and_clean_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    print("\n==================================================")
    print("1. CHECK CLASS IMBALANCE")
    print("==================================================")
    total_cust = len(df)
    churn_counts = df['Churn'].value_counts()
    active_cust = churn_counts.get(0, 0)
    churn_cust = churn_counts.get(1, 0)
    active_pct = (active_cust / total_cust) * 100
    churn_pct = (churn_cust / total_cust) * 100
    
    print(f"Non-Churn Customers: {active_cust} ({active_pct:.2f}%)")
    print(f"Churn Customers:     {churn_cust} ({churn_pct:.2f}%)")
    print("Explanation: Class imbalance exists (approx 73.5% active vs 26.5% churned, or ~3:1 ratio).")
    print("This means predicting the majority class (non-churn) blindly yields 73.5% accuracy.")
    print("We must adjust model thresholds or use balanced class weights to successfully predict the minority class.")

    # Data splitting
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [col for col in X.columns if col not in numerical_features]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    
    # Storage for all evaluation results
    all_results = {}
    
    # --- BASELINE MODELS FOR REFERENCE ---
    # 1. Original Logistic Regression
    lr_orig_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', LogisticRegression(max_iter=1000))])
    lr_orig_pipeline.fit(X_train, y_train)
    y_pred = lr_orig_pipeline.predict(X_test)
    y_probs = lr_orig_pipeline.predict_proba(X_test)[:, 1]
    all_results['Original Logistic Regression'] = {
        'pipeline': lr_orig_pipeline,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }
    
    # 2. Original Random Forest
    rf_orig_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))])
    rf_orig_pipeline.fit(X_train, y_train)
    y_pred = rf_orig_pipeline.predict(X_test)
    y_probs = rf_orig_pipeline.predict_proba(X_test)[:, 1]
    all_results['Original Random Forest'] = {
        'pipeline': rf_orig_pipeline,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }
    
    # 3. KNN Baseline
    knn_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', KNeighborsClassifier(n_neighbors=5))])
    knn_pipeline.fit(X_train, y_train)
    y_pred = knn_pipeline.predict(X_test)
    y_probs = knn_pipeline.predict_proba(X_test)[:, 1]
    all_results['KNN Baseline'] = {
        'pipeline': knn_pipeline,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }

    # ==================================================
    # 2. TRY CLASS WEIGHT (BALANCED LOGISTIC REGRESSION)
    # ==================================================
    print("\nTraining Balanced Logistic Regression (class_weight='balanced')...")
    lr_balanced_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])
    lr_balanced_pipeline.fit(X_train, y_train)
    y_pred = lr_balanced_pipeline.predict(X_test)
    y_probs = lr_balanced_pipeline.predict_proba(X_test)[:, 1]
    all_results['Balanced Logistic Regression'] = {
        'pipeline': lr_balanced_pipeline,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }

    # ==================================================
    # 3. TUNE LOGISTIC REGRESSION
    # ==================================================
    print("\nTuning Logistic Regression via Grid Search...")
    lr_tune_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])
    lr_param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10, 100]
    }
    
    # We optimize for F1 Score
    lr_grid = GridSearchCV(lr_tune_pipeline, param_grid=lr_param_grid, cv=5, scoring='f1', n_jobs=-1)
    lr_grid.fit(X_train, y_train)
    
    best_lr = lr_grid.best_estimator_
    y_pred = best_lr.predict(X_test)
    y_probs = best_lr.predict_proba(X_test)[:, 1]
    all_results['Tuned Logistic Regression'] = {
        'pipeline': best_lr,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }
    print(f"Best Logistic Regression params: {lr_grid.best_params_}")

    # ==================================================
    # 4. TUNE RANDOM FOREST
    # ==================================================
    print("\nTuning Random Forest via Grid Search...")
    rf_tune_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])
    rf_param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [None, 5, 10, 15],
        'classifier__min_samples_split': [2, 5, 10]
    }
    rf_grid = GridSearchCV(rf_tune_pipeline, param_grid=rf_param_grid, cv=5, scoring='f1', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    
    best_rf = rf_grid.best_estimator_
    y_pred = best_rf.predict(X_test)
    y_probs = best_rf.predict_proba(X_test)[:, 1]
    all_results['Tuned Random Forest'] = {
        'pipeline': best_rf,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }
    print(f"Best Random Forest params: {rf_grid.best_params_}")

    # ==================================================
    # 5. DECISION TREE TUNING
    # ==================================================
    print("\nTuning Decision Tree via Grid Search...")
    dt_tune_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=42, class_weight='balanced'))
    ])
    dt_param_grid = {
        'classifier__max_depth': [3, 5, 10, 15, None],
        'classifier__min_samples_split': [2, 5, 10]
    }
    dt_grid = GridSearchCV(dt_tune_pipeline, param_grid=dt_param_grid, cv=5, scoring='f1', n_jobs=-1)
    dt_grid.fit(X_train, y_train)
    
    best_dt = dt_grid.best_estimator_
    y_pred = best_dt.predict(X_test)
    y_probs = best_dt.predict_proba(X_test)[:, 1]
    all_results['Tuned Decision Tree'] = {
        'pipeline': best_dt,
        'metrics': [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_probs)],
        'y_probs': y_probs
    }
    print(f"Best Decision Tree params: {dt_grid.best_params_}")

    # ==================================================
    # 6. COMPARE BASELINE VS TUNED MODELS
    # ==================================================
    comparison_data = []
    for model_name, data in all_results.items():
        metrics = data['metrics']
        comparison_data.append({
            'Model': model_name,
            'Accuracy': round(metrics[0], 3),
            'Precision': round(metrics[1], 3),
            'Recall': round(metrics[2], 3),
            'F1 Score': round(metrics[3], 3),
            'ROC-AUC': round(metrics[4], 3)
        })
        
    df_comp = pd.DataFrame(comparison_data)
    print("\n==================================================")
    print("6. COMPARE BASELINE VS TUNED MODELS")
    print("==================================================")
    print(df_comp.to_string(index=False))

    # ==================================================
    # 7. CONFUSION MATRIX FOR BEST OF EACH TYPE
    # ==================================================
    best_type_models = {
        'Logistic Regression': all_results['Tuned Logistic Regression']['pipeline'],
        'Random Forest': all_results['Tuned Random Forest']['pipeline'],
        'Decision Tree': all_results['Tuned Decision Tree']['pipeline']
    }
    
    for name, pipeline in best_type_models.items():
        y_pred = pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False)
        plt.title(f'Tuned {name} Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        filename = f"plots/tuned_{name.lower().replace(' ', '_')}_confusion_matrix.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved confusion matrix: {filename}")

    # ==================================================
    # 8. ROC CURVE
    # ==================================================
    plt.figure(figsize=(8, 6))
    for name, pipeline in best_type_models.items():
        y_probs = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_probs)
        auc = roc_auc_score(y_test, y_probs)
        plt.plot(fpr, tpr, label=f"Tuned {name} (AUC = {auc:.3f})")
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Tuned Models ROC Curves Comparison')
    plt.legend(loc='lower right')
    plt.savefig('plots/tuned_models_roc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved joint ROC curve to plots/tuned_models_roc_curve.png")

    # ==================================================
    # 9. MODEL SELECTION
    # ==================================================
    # Model Selection: We evaluate the trade-off.
    # Tuned Random Forest or Tuned Logistic Regression?
    # Let's inspect the metrics programmatically.
    lr_metrics = all_results['Tuned Logistic Regression']['metrics'] # Acc, Prec, Rec, F1, AUC
    rf_metrics = all_results['Tuned Random Forest']['metrics']
    
    # We choose the Tuned Random Forest or Tuned Logistic Regression based on F1-score & ROC-AUC.
    # Usually, Tuned Random Forest or Tuned Logistic Regression with class weights provides the best balance.
    # Logistic Regression has high Recall (~80%) but lower Precision (~49%), meaning it gets a lot of False Positives.
    # Random Forest has a slightly higher F1 Score and ROC-AUC, and better Precision, while keeping reasonable Recall.
    # Let's determine which has the highest F1 score.
    
    best_candidate_name = 'Tuned Random Forest' if rf_metrics[3] >= lr_metrics[3] else 'Tuned Logistic Regression'
    best_candidate_pipeline = all_results[best_candidate_name]['pipeline']
    best_metrics = all_results[best_candidate_name]['metrics']
    
    print("\n==================================================")
    print("9. MODEL SELECTION DECISION")
    print("==================================================")
    print(f"Selected Candidate: {best_candidate_name}")
    print(f"  Accuracy:  {best_metrics[0]:.3f}")
    print(f"  Precision: {best_metrics[1]:.3f}")
    print(f"  Recall:    {best_metrics[2]:.3f}")
    print(f"  F1 Score:  {best_metrics[3]:.3f}")
    print(f"  ROC-AUC:   {best_metrics[4]:.3f}")
    print("\nExplanation:")
    if best_candidate_name == 'Tuned Random Forest':
        print("Tuned Random Forest provides the best F1 Score and high ROC-AUC. While Tuned Logistic Regression ")
        print("has a higher Recall, it flags way too many false alarms (Precision is low). Tuned Random Forest ")
        print("provides a more commercially balanced solution by retaining decent Recall while significantly improving Precision.")
    else:
        print("Tuned Logistic Regression is selected because it achieves the highest F1 Score and excellent Recall, ")
        print("successfully capturing a high proportion of customers likely to churn without overly degrading Precision.")

    # ==================================================
    # 10. SAVE BEST MODEL (Self-contained Pipeline)
    # ==================================================
    model_save_path = "models/best_churn_model.pkl"
    joblib.dump(best_candidate_pipeline, model_save_path)
    print(f"\nSaved best model pipeline to {model_save_path}")

    # ==================================================
    # 11. FEATURE IMPORTANCE / INTERPRETABILITY
    # ==================================================
    print("\n==================================================")
    print("11. FEATURE IMPORTANCE / INTERPRETABILITY")
    print("==================================================")
    
    # Extract feature names from preprocessing ColumnTransformer
    # We must retrieve names after OneHotEncoder has transformed the columns
    clf = best_candidate_pipeline.named_steps['classifier']
    ct = best_candidate_pipeline.named_steps['preprocessor']
    
    # Get numeric names
    num_cols = numerical_features
    # Get categorical names after OHE
    ohe = ct.named_transformers_['cat'].named_steps['encoder']
    cat_cols_raw = categorical_features
    cat_cols_encoded = list(ohe.get_feature_names_out(cat_cols_raw))
    
    all_feature_names = num_cols + cat_cols_encoded
    
    if best_candidate_name == 'Tuned Logistic Regression':
        # Show coefficients
        coefs = clf.coef_[0]
        feat_imp_df = pd.DataFrame({
            'Feature': all_feature_names,
            'Coefficient': coefs
        })
        feat_imp_df['Importance/AbsCoef'] = feat_imp_df['Coefficient'].abs()
        feat_imp_df = feat_imp_df.sort_values(by='Importance/AbsCoef', ascending=False).drop(columns=['Importance/AbsCoef'])
        feat_imp_df['Effect on Churn'] = feat_imp_df['Coefficient'].apply(lambda x: 'Increases Churn Risk (Positive)' if x > 0 else 'Decreases Churn Risk (Negative)')
        # Print top 15 features
        print(feat_imp_df.head(15).to_string(index=False))
        
    else:
        # Show feature importances (Random Forest)
        importances = clf.feature_importances_
        feat_imp_df = pd.DataFrame({
            'Feature': all_feature_names,
            'Importance': importances
        })
        feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)
        
        # Approximate effect based on random forest correlations or coefficient directions
        # Since tree importances are non-negative, we describe their predictive weight
        feat_imp_df['Effect on Churn'] = "Predictive Indicator (Non-linear)"
        print(feat_imp_df.head(15).to_string(index=False))
        
    # ==================================================
    # 12. CONFIRMATION OF SAVED MODEL LOADING
    # ==================================================
    print("\n==================================================")
    print("12. RELOADING VERIFICATION")
    print("==================================================")
    loaded_pipeline = joblib.load(model_save_path)
    # Perform a simple check
    test_score = loaded_pipeline.score(X_test, y_test)
    print("Successfully loaded the saved pipeline from disk!")
    print(f"Verification Score (Accuracy on Test set): {test_score:.3f}")
    
    print("\nModel tuning execution completed successfully.")


if __name__ == "__main__":
    main()
