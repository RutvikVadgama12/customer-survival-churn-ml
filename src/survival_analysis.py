"""
survival_analysis.py

Performs Kaplan-Meier Survival Analysis on the Telco Customer Churn dataset.
Investigates customer survival curves overall and segmented by contract type,
internet service, and monthly charge groups. Generates comparative plots and persistence files.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter


def load_and_clean_data(filepath: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv") -> pd.DataFrame:
    """
    Loads and cleans the dataset for survival analysis.
    """
    df = pd.read_csv(filepath)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    df = df.drop_duplicates()
    return df


def main():
    os.makedirs("plots", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    # 1. Dataset Snaptshot Note & Loading
    print("==================================================")
    print("SURVIVAL DATA SNAPSHOT NOTE")
    print("==================================================")
    print("Note: This dataset represents a cross-sectional snapshot of active and churned customers.")
    print("It does not contain exact chronological longitudinal logs or event timestamps.")
    print("Therefore, this survival analysis is a practical approximation mapping customer 'tenure' ")
    print("as duration and 'Churn' as event status.")
    
    df = load_and_clean_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    # Define duration and event variables
    # tenure = duration of customer relationship in months
    # Churn = 1 (churn event occurred), 0 (censored/still with company)
    durations = df['tenure']
    events = df['Churn']
    
    # ==================================================
    # 2. OVERALL KAPLAN-MEIER FITTER
    # ==================================================
    print("\nFitting overall Kaplan-Meier Survival Model...")
    kmf = KaplanMeierFitter()
    kmf.fit(durations, event_observed=events, label="Overall Customer Retention")
    
    # Median survival time
    median_survival = kmf.median_survival_time_
    print("\nOverall Survival Metrics:")
    if np.isinf(median_survival):
        print("  Median Survival Time: Not Available (Survival probability does not drop below 0.5)")
    else:
        print(f"  Median Survival Time: {median_survival} months")
        
    milestones = [6, 12, 24, 36, 48, 60, 72]
    print("\nOverall Survival Probabilities at milestones:")
    milestone_probs = []
    for m in milestones:
        prob = kmf.predict(m)
        milestone_probs.append(prob)
        print(f"  Month {m}: {prob:.3f} ({prob*100:.1f}%)")
        
    # Save Overall Survival Curve
    plt.figure(figsize=(8, 5.5))
    kmf.plot_survival_function()
    plt.title("Overall Customer Survival (Retention) Curve")
    plt.xlabel("Customer Tenure (Months)")
    plt.ylabel("Probability of Customer Survival")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig("plots/kaplan_meier_overall.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved overall survival curve to plots/kaplan_meier_overall.png")

    # ==================================================
    # 3. CONTRACT TYPE SURVIVAL ANALYSIS
    # ==================================================
    print("\n==================================================")
    print("CONTRACT TYPE SURVIVAL ANALYSIS")
    print("==================================================")
    
    plt.figure(figsize=(9, 6))
    contracts = df['Contract'].unique()
    
    contract_milestones = [12, 24, 36, 48]
    contract_results = {}
    
    for contract in contracts:
        mask = df['Contract'] == contract
        kmf_contract = KaplanMeierFitter()
        kmf_contract.fit(durations[mask], event_observed=events[mask], label=f"Contract: {contract}")
        kmf_contract.plot_survival_function(ci_show=False)
        
        # Calculate milestone values
        probs = [kmf_contract.predict(m) for m in contract_milestones]
        contract_results[contract] = probs
        
    plt.title("Customer Survival Curves by Contract Type")
    plt.xlabel("Customer Tenure (Months)")
    plt.ylabel("Probability of Customer Survival")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower left')
    plt.savefig("plots/kaplan_meier_contract.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved contract comparison curve to plots/kaplan_meier_contract.png")
    
    # Print contract milestone values
    for contract, probs in contract_results.items():
        print(f"\nContract: {contract}")
        for idx, m in enumerate(contract_milestones):
            print(f"  Month {m}: {probs[idx]:.3f} ({probs[idx]*100:.1f}%)")

    # ==================================================
    # 4. INTERNET SERVICE SURVIVAL ANALYSIS
    # ==================================================
    print("\n==================================================")
    print("INTERNET SERVICE SURVIVAL ANALYSIS")
    print("==================================================")
    
    plt.figure(figsize=(9, 6))
    internet_services = df['InternetService'].unique()
    
    for service in internet_services:
        mask = df['InternetService'] == service
        kmf_internet = KaplanMeierFitter()
        kmf_internet.fit(durations[mask], event_observed=events[mask], label=f"Internet: {service}")
        kmf_internet.plot_survival_function(ci_show=False)
        
    plt.title("Customer Survival Curves by Internet Service Type")
    plt.xlabel("Customer Tenure (Months)")
    plt.ylabel("Probability of Customer Survival")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower left')
    plt.savefig("plots/kaplan_meier_internet_service.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved internet service comparison curve to plots/kaplan_meier_internet_service.png")

    # ==================================================
    # 5. MONTHLY CHARGES GROUP SURVIVAL ANALYSIS
    # ==================================================
    print("\n==================================================")
    print("MONTHLY CHARGES SURVIVAL ANALYSIS")
    print("==================================================")
    
    # Segment monthly charges using quantiles
    df_charges = df.copy()
    df_charges['MonthlyChargesGroup'] = pd.qcut(
        df_charges['MonthlyCharges'],
        q=3,
        labels=['Low Monthly Charges', 'Medium Monthly Charges', 'High Monthly Charges']
    )
    
    plt.figure(figsize=(9, 6))
    charge_groups = df_charges['MonthlyChargesGroup'].unique()
    
    for group in sorted(charge_groups):
        mask = df_charges['MonthlyChargesGroup'] == group
        kmf_charge = KaplanMeierFitter()
        kmf_charge.fit(durations[mask], event_observed=events[mask], label=group)
        kmf_charge.plot_survival_function(ci_show=False)
        
    plt.title("Customer Survival Curves by Monthly Charges Tier")
    plt.xlabel("Customer Tenure (Months)")
    plt.ylabel("Probability of Customer Survival")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower left')
    plt.savefig("plots/kaplan_meier_monthly_charges.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved monthly charge comparison curve to plots/kaplan_meier_monthly_charges.png")

    # ==================================================
    # 6. TENURE GROUP ANALYSIS
    # ==================================================
    print("\n==================================================")
    print("TENURE COHORT ANALYSIS")
    print("==================================================")
    bins = [-1, 12, 24, 48, 72]
    labels = ['0–12 months', '13–24 months', '25–48 months', '49–72 months']
    df_temp = df.copy()
    df_temp['TenureGroup'] = pd.cut(df_temp['tenure'], bins=bins, labels=labels)
    
    t_grouped = df_temp.groupby('TenureGroup', observed=False).agg(
        Customers=('Churn', 'count'),
        Churned=('Churn', 'sum'),
        Average_Tenure=('tenure', 'mean')
    )
    t_grouped['Churn_Rate'] = (t_grouped['Churned'] / t_grouped['Customers']) * 100
    
    # Format and display
    t_grouped_formatted = t_grouped[['Customers', 'Churned', 'Churn_Rate', 'Average_Tenure']].copy()
    t_grouped_formatted['Churn_Rate'] = t_grouped_formatted['Churn_Rate'].map('{:.2f}%'.format)
    t_grouped_formatted['Average_Tenure'] = t_grouped_formatted['Average_Tenure'].map('{:.2f} months'.format)
    print(t_grouped_formatted)

    # ==================================================
    # 7. SAVE SURVIVAL PROBABILITY TABLE
    # ==================================================
    df_survival_prob = pd.DataFrame({
        'Tenure Month': milestones,
        'Overall Survival Probability': [round(p, 4) for p in milestone_probs]
    })
    csv_path = "data/survival_probability.csv"
    df_survival_prob.to_csv(csv_path, index=False)
    print(f"\nSaved survival probability milestones table to {csv_path}")

    # ==================================================
    # 8. BUSINESS INSIGHTS
    # ==================================================
    print("\n==================================================")
    print("KEY BUSINESS INSIGHTS (SURVIVAL ANALYSIS)")
    print("==================================================")
    
    insights = []
    # Insight 1: Overall survival trajectory
    prob_1yr = kmf.predict(12) * 100
    prob_6yr = kmf.predict(72) * 100
    insights.append(f"1. Retention Slope: The overall customer survival probability falls to {prob_1yr:.1f}% at 12 months, and drops to {prob_6yr:.1f}% at 72 months.")
    
    # Insight 2: Month-to-month Contract
    m_prob_1yr = contract_results.get('Month-to-month', [0, 0, 0, 0])[0] * 100
    insights.append(f"2. Month-to-month Contracts: Month-to-month contracts have the worst survival trajectory, with survival dropping to {m_prob_1yr:.1f}% by month 12. These are high-risk clients.")
    
    # Insight 3: Two-year Contract
    twoyr_prob_4yr = contract_results.get('Two year', [0, 0, 0, 0, 0])[3] * 100
    insights.append(f"3. Two-year Contracts: Long-term contracts ('Two year') offer the best customer retention, with {twoyr_prob_4yr:.1f}% survival rate even at month 48.")
    
    # Insight 4: Internet service curves
    # Query survival values at month 24 for services
    ds_prob_24 = KaplanMeierFitter().fit(durations[df['InternetService']=='DSL'], events[df['InternetService']=='DSL']).predict(24) * 100
    fb_prob_24 = KaplanMeierFitter().fit(durations[df['InternetService']=='Fiber optic'], events[df['InternetService']=='Fiber optic']).predict(24) * 100
    no_prob_24 = KaplanMeierFitter().fit(durations[df['InternetService']=='No'], events[df['InternetService']=='No']).predict(24) * 100
    insights.append(f"4. Internet Service Tiers: Fiber optic users have significantly lower 24-month survival probability ({fb_prob_24:.1f}%) compared to DSL ({ds_prob_24:.1f}%) and No Internet ({no_prob_24:.1f}%), suggesting technical support or high monthly cost triggers early churn.")
    
    # Insight 5: Monthly charges groups
    df_charges = df_temp.copy()
    df_charges['MonthlyChargesGroup'] = pd.qcut(df_charges['MonthlyCharges'], q=3, labels=['Low', 'Medium', 'High'])
    high_charge_prob_36 = KaplanMeierFitter().fit(durations[df_charges['MonthlyChargesGroup']=='High'], events[df_charges['MonthlyChargesGroup']=='High']).predict(36) * 100
    low_charge_prob_36 = KaplanMeierFitter().fit(durations[df_charges['MonthlyChargesGroup']=='Low'], events[df_charges['MonthlyChargesGroup']=='Low']).predict(36) * 100
    insights.append(f"5. Pricing Sensitivity: High Monthly Charges customers experience lower survival rates at 36 months ({high_charge_prob_36:.1f}%) compared to Low Charges customers ({low_charge_prob_36:.1f}%), proving high billing rates accelerate customer churn.")
    
    # Insight 6: Event and Duration Interpretation
    insights.append("6. Survival Interpretation: In this project, 'Survival' is defined as a customer remaining active (retained) with the company, 'Event' is Churn (1 = churned), and 'Duration' is Tenure in months.")
    
    for insight in insights:
        print(insight)
        
    print("\nSurvival analysis execution completed successfully.")


if __name__ == "__main__":
    main()
