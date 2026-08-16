"""
train_models.py

Trains and compares multiple machine learning models (Logistic Regression,
Decision Tree, Random Forest, KNN) on the Telco Customer Churn dataset.
Generates metrics, confusion matrices, ROC curves, and performance comparison bar charts.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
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
    classification_report,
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
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # 1. Clean TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Note: NaNs in TotalCharges will be imputed inside the scikit-learn pipeline.
    
    # 2. Convert target Churn to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # 3. Remove customerID
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # 4. Remove duplicate rows
    df = df.drop_duplicates()
    
    print(f"Cleaned dataset shape: {df.shape}")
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
    # Make sure plots/ directory exists
    os.makedirs("plots", exist_ok=True)
    
    # 1. Load and clean
    df = load_and_clean_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    # 2. Define Features and Target
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [col for col in X.columns if col not in numerical_features]
    
    # 3. Train Test Split (Stratified to handle class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    print(f"Split completed: X_train shape = {X_train.shape}, X_test shape = {X_test.shape}")
    
    # 4. Create preprocessor
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    
    # 5. Define Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = []
    roc_data = {}
    
    # 6. Train and Evaluate each Model
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        
        # Build complete Pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        # Fit on training data ONLY to prevent leakage
        pipeline.fit(X_train, y_train)
        
        # Predict on test data
        y_pred = pipeline.predict(X_test)
        y_probs = pipeline.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_probs)
        
        results.append({
            'Model': model_name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC-AUC': auc
        })
        
        # Store ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_probs)
        roc_data[model_name] = (fpr, tpr, auc)
        
        # 7. Confusion Matrix Plotting
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f'{model_name} Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        filename = f"plots/{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved confusion matrix plot: {filename}")
        
    # 8. Create comparison dataframe
    df_results = pd.DataFrame(results)
    print("\n==================================================")
    print("MODEL COMPARISON TABLE")
    print("==================================================")
    # Round to 3 decimal places
    df_results_rounded = df_results.copy()
    for col in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']:
        df_results_rounded[col] = df_results_rounded[col].round(3)
    print(df_results_rounded.to_string(index=False))
    
    # 9. Plot ROC Curve for all models combined
    plt.figure(figsize=(8, 6))
    for model_name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc='lower right')
    plt.savefig('plots/model_roc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved ROC curve comparison plot: plots/model_roc_curve.png")
    
    # 10. Save F1 and AUC comparison bar charts
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=df_results, x='Model', y='F1 Score', hue='Model', palette='viridis', legend=False)
    plt.title('Model F1-Score Comparison')
    plt.ylim(0, 1)
    for p in plt.gca().patches:
        plt.gca().annotate(f'{p.get_height():.3f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha='center', va='baseline', fontsize=11, xytext=(0, 5), textcoords='offset points')
    plt.savefig('plots/model_f1_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=df_results, x='Model', y='ROC-AUC', hue='Model', palette='viridis', legend=False)
    plt.title('Model ROC-AUC Comparison')
    plt.ylim(0, 1)
    for p in plt.gca().patches:
        plt.gca().annotate(f'{p.get_height():.3f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha='center', va='baseline', fontsize=11, xytext=(0, 5), textcoords='offset points')
    plt.savefig('plots/model_auc_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved model comparison bar charts under plots/ folder.")
    
    # 11. Final Model Selection Decision
    # Recall and F1 Score are highly prioritized in customer churn analysis.
    # A false negative (missing a churning customer) is much more expensive than a false positive (offering a discount/re-engaging an active customer).
    # Therefore, we choose the model with the best balance of Recall, F1 Score, and ROC-AUC.
    
    # Sort results by Recall first, then F1, then AUC
    df_sorted = df_results.sort_values(by=['Recall', 'F1 Score', 'ROC-AUC'], ascending=False)
    best_model_name = df_sorted.iloc[0]['Model']
    best_row = df_sorted.iloc[0]
    
    print("\n==================================================")
    print("FINAL MODEL SELECTION")
    print("==================================================")
    print(f"Best Model: {best_model_name}")
    print(f"  Accuracy:  {best_row['Accuracy']:.3f}")
    print(f"  Precision: {best_row['Precision']:.3f}")
    print(f"  Recall:    {best_row['Recall']:.3f} (Highest among all models)")
    print(f"  F1 Score:  {best_row['F1 Score']:.3f}")
    print(f"  ROC-AUC:   {best_row['ROC-AUC']:.3f}")
    print("\nWhy Selected:")
    print("In customer churn prediction, capturing the highest percentage of actual churners (Recall) is the priority.")
    print("Missing a churning customer (False Negative) means losing them forever, which is costly.")
    print(f"'{best_model_name}' achieves the best Recall performance, making it the most viable model for proactive customer retention outreach.")


if __name__ == "__main__":
    main()
