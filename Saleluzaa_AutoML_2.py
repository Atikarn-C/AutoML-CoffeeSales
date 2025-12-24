# -*- coding: utf-8 -*-
import numpy as np
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # <-- ADDED IMPORT
import shap
import os
import json  # <-- ADD THIS IMPORT

# --- 1. IMPORT DATA PREPARATION FUNCTION ---
try:
    from Data_preparation_2 import get_prepared_data
except ImportError:
    print("Error: Could not import 'Data_preparation_2.py'.")
    print("Make sure both 'Data_preparation_2.py' and 'Saleluzaa_AutoML.py' are in the same folder.")
    exit()

# --- 2. HELPER FUNCTION FOR FUTURE PREDICTION ---
# !!! WARNING: This function will need to be updated!
# It doesn't know how to load the new group-based models.
def predict_future_menu(automl_model, menu_name, days_to_predict, daily_feat_df, feature_cols_list):
    """
    Predicts the future sales for a single menu using autoregression.
    (Note: This function must be updated to load the correct model
     based on the menu's 'Menu_Group')
    """
    print(f"--- Generating future prediction for: {menu_name} ---")
    # (This function will be updated in the next step)
    
    # Quick-fix to prevent crashes for now
    if not isinstance(automl_model, AutoML):
        print(f"Error: Invalid model passed for {menu_name}. Expected AutoML object.")
        return None

    menu_history = daily_feat_df[daily_feat_df["Menu_Name"] == menu_name].copy()
    if menu_history.empty:
        print(f"Error: No historical data for menu '{menu_name}'.")
        return None

    menu_history = menu_history.sort_values("Date")
    last_known_row = menu_history.iloc[-1]
    last_known_date = pd.to_datetime(last_known_row["Date"])
    sales_history = list(menu_history["Amount_of_Sale"])
    
    future_predictions = []
    
    for i in range(1, days_to_predict + 1):
        new_date = last_known_date + pd.Timedelta(days=i)
        sale_yesterday = sales_history[-1]
        sale_last_week = sales_history[-7] if len(sales_history) >= 7 else 0
        
        new_row = {
            "Weeksort": new_date.weekday() + 1,
            "Monthsort": new_date.month,
            "Menu_Name": menu_name,
            "sale_yesterday": sale_yesterday,
            "sale_last_week": sale_last_week,
            "is_weekend": 1 if (new_date.weekday() + 1) in [6, 7] else 0,
            "is_holiday": 0
        }
        
        final_row_data = {}
        for col in feature_cols_list:
            final_row_data[col] = new_row.get(col, 0) 

        X_future = pd.DataFrame([final_row_data], columns=feature_cols_list)
        predicted_sale = automl_model.predict(X_future)[0]
        predicted_sale = max(0, round(predicted_sale))
        
        sales_history.append(predicted_sale)
        future_predictions.append({
            "Date": new_date,
            "Menu_Name": menu_name,
            "Predicted_Sale": predicted_sale
        })

    return pd.DataFrame(future_predictions)


# --- 2.5. HELPER FUNCTION FOR FEATURE IMPORTANCE ---
def get_feature_importance(automl_obj, feature_names):
    """
    Extract feature importance from a FLAML AutoML object.
    """
    est = automl_obj.model
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=feature_names)
    if hasattr(est, "get_booster"):
        booster = est.get_booster()
        score = booster.get_score(importance_type="weight")
        imp = {feature_names[int(k[1:])]: v for k, v in score.items()}
        return pd.Series(imp, index=feature_names).fillna(0)
    print(f"Warning: Model type {type(est)} may not support feature importance.")
    return pd.Series(np.zeros(len(feature_names)), index=feature_names)


# --- 3. PREPARE DATA ---
RAW_DATA_PATH = "00_Coffe_sales(1).csv" # <-- Set your path here if needed
MODEL_SAVE_PATH = "coffee_sales_flaml.pkl" # We will save multiple models
GRAPH_SAVE_FOLDER = "graphs"

if not os.path.exists(GRAPH_SAVE_FOLDER):
    os.makedirs(GRAPH_SAVE_FOLDER)
    print(f"Created directory: {GRAPH_SAVE_FOLDER}")

try:
    daily_feat = get_prepared_data(RAW_DATA_PATH)
except FileNotFoundError:
    print(f"\n--- AutoML Script FAILED ---")
    print(f"Error: Could not find the file at '{RAW_DATA_PATH}'")
    exit()

print("--- Converting 'Menu_Name' to category dtype ---")
daily_feat['Menu_Name'] = daily_feat['Menu_Name'].astype('category')
daily_feat['Menu_Group'] = daily_feat['Menu_Group'].astype('category')


# --- 3.5. Holiday vs Normal Day Sales Plot ---
try:
    print("\n--- Generating Holiday vs Normal Day Plot ---")
    holiday_avg = daily_feat.groupby("is_holiday")["Amount_of_Sale"].mean()
    plt.figure(figsize=(6, 4))
    holiday_avg.plot(kind="bar", color=["gray", "orange"])
    plt.xticks([0, 1], ["Normal Day", "Holiday"], rotation=0)
    plt.title("Average Sales: Holiday vs Normal Day")
    plt.ylabel("Average Amount_of_Sale")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_SAVE_FOLDER, "graph_holiday_vs_normal_avg.png"))
    print(f"Saved {GRAPH_SAVE_FOLDER}/graph_holiday_vs_normal_avg.png")
    plt.close()
except Exception as e:
    print(f"Could not generate holiday plot: {e}")


# --- 4. DEFINE FEATURES AND TARGET ---
# 'Menu_Group' is NOT a feature (we use it for filtering)
# 'Menu_Name' IS a feature (so 'Low_Sellers' model can learn from different items)
feature_cols = [
    "Weeksort",
    "Monthsort",
    "Menu_Name", # <-- Keep this!
    "sale_yesterday",
    "sale_last_week",
    "is_weekend",
    "is_holiday",
]
target_col = "Amount_of_Sale"


# --- 5 to 10. RUN AUTML (IN A LOOP) & EVALUATE ---
print("\n--- Starting Group-Based AutoML Training ---")

menu_groups = daily_feat['Menu_Group'].unique()
all_models = {} # We'll save our trained models here
all_group_metrics = [] # To store R2/MAE for each group
all_per_menu_metrics = [] # To store R2/MAE for each menu

for group in menu_groups:
    print(f"\n=========================================")
    print(f"--- Training Model for Group: {group} ---")
    print(f"=========================================")
    
    # 1. Filter data for this group
    group_data = daily_feat[daily_feat['Menu_Group'] == group].copy()
    
    # As 'Menu_Name' is a category, we need to remove unused categories
    group_data['Menu_Name'] = group_data['Menu_Name'].cat.remove_unused_categories()
    
    if len(group_data) < 100:
        print(f"Skipping group '{group}', not enough data (found {len(group_data)} rows).")
        continue

    # 2. Prepare data for this group
    X = group_data[feature_cols]
    y = group_data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Setup AutoML for this group
    automl = AutoML()
    settings = {
        "time_budget": 60,  #  (1 minutes) *per group*
        "task": "regression",
        "metric": "r2",
        "log_file_name": f"coffee_flaml_{group}.log",
        "verbose": 1,
        

    }
    
    # 4. Fit the model
    automl.fit(X_train=X_train, y_train=y_train, **settings)
    print(f"--- Training Complete for: {group} ---")
    print("Best model:", automl.model.estimator)

    # 5. Check Test Performance for this group
    print(f"\n--- Test Set Performance ({group}) ---")
    y_pred = automl.predict(X_test)
    r2_test = r2_score(y_test, y_pred)
    mae_test = mean_absolute_error(y_test, y_pred)
    print(f"Test R2 ({group}): {r2_test:.4f}")
    print(f"Test MAE ({group}): {mae_test:.4f}")
    
    # Store metrics
    all_group_metrics.append({
        "Group": group,
        "R2": r2_test,
        "MAE": mae_test,
        "Samples": len(group_data)
    })
    
    # 6.5. Per-Menu Performance (within this group)
    menus_in_test = X_test['Menu_Name'].unique()
    for menu in menus_in_test:
        menu_mask = (X_test['Menu_Name'] == menu)
        y_true_menu = y_test[menu_mask]
        y_pred_menu = y_pred[menu_mask]
        if len(y_true_menu) > 1:
            all_per_menu_metrics.append({
                "Group": group,
                "Menu": menu,
                "R2": r2_score(y_true_menu, y_pred_menu),
                "MAE": mean_absolute_error(y_true_menu, y_pred_menu),
                "Samples": len(y_true_menu)
            })

    # 7. Feature Importance for this group
    try:
        imp_series = get_feature_importance(automl, feature_cols).sort_values(ascending=False)
        plt.figure(figsize=(10, 5))
        imp_series.plot(kind='barh')
        plt.title(f"Feature Importance ({group})")
        plt.tight_layout()
        plt.savefig(os.path.join(GRAPH_SAVE_FOLDER, f"graph_feature_importance_{group}.png"))
        print(f"Saved {GRAPH_SAVE_FOLDER}/graph_feature_importance_{group}.png")
        plt.close()
    except Exception as e:
        print(f"Could not get feature importance for {group}: {e}")

    # 8. SHAP (Optional, can be slow)
    # ... (You can add the SHAP code here if you want) ...

    # 9. Anomaly Detection for this group
    residuals = y_test - y_pred
    anomaly_df = X_test.copy()
    anomaly_df["Actual_Sale"] = y_test
    anomaly_df["Predicted_Sale"] = np.round(y_pred, 2)
    anomaly_df["Error"] = residuals
    anomaly_df = anomaly_df.sort_values(by="Error", key=abs, ascending=False)
    print(f"\nTop 5 Anomalies ({group}):")
    print(anomaly_df.head(5))
    
    # 10. Save the model
    model_save_name = f"coffee_flaml_{group}.pkl"
    try:
        with open(model_save_name, "wb") as f:
            pickle.dump(automl, f)
        print(f"\nModel saved to: {model_save_name}")
    except Exception as e:
        print(f"\nError: Could not save model. {e}")
        
    # Store model in our dictionary
    all_models[group] = automl

print("\n--- All Group Model Training Complete! ---")

# --- 11. OVERALL RESULTS & GRAPHS ---
print("\n--- Overall Model Performance by Group ---")
if all_group_metrics:
    group_metrics_df = pd.DataFrame(all_group_metrics).sort_values(by="R2", ascending=False)
    print(group_metrics_df.to_string(index=False, float_format="%.3f"))

print("\n--- Overall Model Performance by Menu (Top 10) ---")
if all_per_menu_metrics:
    menu_metrics_df = pd.DataFrame(all_per_menu_metrics).sort_values(by="R2", ascending=False)
    print(menu_metrics_df.head(10).to_string(index=False, float_format="%.3f"))
    
    # Plot Per-Menu R2
    plot_df = menu_metrics_df[menu_metrics_df['Samples'] > 10].sort_values("R2", ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=plot_df.head(20), x="Menu", y="R2", hue="Group", dodge=False)
    plt.xticks(rotation=45, ha="right")
    plt.title("Top 20 Model Accuracy (R2) per Menu (min 10 samples)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_SAVE_FOLDER, "graph_per_menu_r2.png"))
    print(f"Saved {GRAPH_SAVE_FOLDER}/graph_per_menu_r2.png")
    plt.close()

# --- 12. & 13. FUTURE PREDICTION ---
print("\n--- Generating Future Predictions ---")
# This part is now more complex. We need to load the *correct* model
# for each menu.

# Create a mapping of Menu -> Group
menu_to_group_map = daily_feat[['Menu_Name', 'Menu_Group']].drop_duplicates().set_index('Menu_Name')['Menu_Group'].to_dict()

all_menu_names = daily_feat["Menu_Name"].unique()
all_future_predictions = []

for menu in all_menu_names:
    group = menu_to_group_map.get(menu)
    if group not in all_models:
        print(f"Skipping prediction for '{menu}', model for group '{group}' not found.")
        continue
    
    # Load the correct model
    model_for_menu = all_models[group]
    
    menu_pred = predict_future_menu(model_for_menu, menu, 30, daily_feat, feature_cols)
    if menu_pred is not None:
        all_future_predictions.append(menu_pred)

# --- 13. PLOT OVERALL FUTURE PREDICTION ---
if all_future_predictions:
    all_future_df = pd.concat(all_future_predictions)
    overall_sales = all_future_df.groupby("Date")["Predicted_Sale"].sum().reset_index()

    print(overall_sales.head())
    plt.figure(figsize=(10, 4))
    plt.plot(overall_sales["Date"], overall_sales["Predicted_Sale"])
    plt.title("Future Predicted OVERALL Sales (30 days)")
    plt.ylabel("Total Predicted Sales")
    plt.xlabel("Date")
    plt.grid(True)
    plt.savefig(os.path.join(GRAPH_SAVE_FOLDER, "graph_future_overall_sales.png"))
    print(f"Saved {GRAPH_SAVE_FOLDER}/graph_future_overall_sales.png")
    plt.close()

print("\n--- All tasks complete! ---")

# --- 14. BUSINESS INSIGHTS & RECOMMENDATIONS ---
print("\n=========================================")
print("===== 📈 Business Insights & Recommendations =====")
print("=========================================")

# Load the insights from data preparation
try:
    with open("summary_insight.json", "r", encoding="utf-8") as f:
        insights = json.load(f)
    best_day = insights.get("best_day_of_week", "N/A")
    worst_day = insights.get("worst_day_of_week", "N/A")
    best_menu = insights.get("best_menu", "N/A")
except FileNotFoundError:
    print("Warning: 'summary_insight.json' not found. Run Data_preparation_2.py to create it.")
    best_day, worst_day, best_menu = "N/A", "N/A", "N/A"
except Exception as e:
    print(f"Error loading 'summary_insight.json': {e}")
    best_day, worst_day, best_menu = "N/A", "N/A", "N/A"

# Check if models were trained
if not all_group_metrics or group_metrics_df.empty:
    print("\n--- No models were trained. Cannot provide model-driven insights. ---")
    print(f"• Best Selling Menu: {best_menu}")
    print(f"• Highest Sales Day: {best_day}")
    print(f"• Lowest Sales Day: {worst_day}")
else:
    print(f"\n--- Overall Business Insights (from Data) ---")
    print(f"• 💰 Best Selling Menu: {best_menu}")
    print(f"• 🚀 Highest Sales Day: {best_day}")
    print(f"• 📉 Lowest Sales Day: {worst_day}")
    
    print(f"\n--- Model-Driven Insights (from AI) ---")
    
    # Get most predictable group
    top_group_df = group_metrics_df.iloc[0]
    top_group_name = top_group_df['Group']
    print(f"• 🎯 Most Predictable Group: {top_group_name} (R2: {top_group_df['R2']:.2f})")

    # Get feature importance for the most predictable group
# --- 14. BUSINESS INSIGHTS & RECOMMENDATIONS ---
print("\n=========================================")
print("===== 📈 Business Insights & Recommendations =====")
print("=========================================")

# Load the insights from data preparation
try:
    with open("summary_insight.json", "r", encoding="utf-8") as f:
        insights = json.load(f)
    best_day = insights.get("best_day_of_week", "N/A")
    worst_day = insights.get("worst_day_of_week", "N/A")
    best_menu = insights.get("best_menu", "N/A")
except FileNotFoundError:
    print("Warning: 'summary_insight.json' not found. Run Data_preparation_2.py to create it.")
    best_day, worst_day, best_menu = "N/A", "N/A", "N/A"
except Exception as e:
    print(f"Error loading 'summary_insight.json': {e}")
    best_day, worst_day, best_menu = "N/A", "N/A", "N/A"

# Check if models were trained
if not all_group_metrics or group_metrics_df.empty:
    print("\n--- No models were trained. Cannot provide model-driven insights. ---")
    print(f"• Best Selling Menu: {best_menu}")
    print(f"• Highest Sales Day: {best_day}")
    print(f"• Lowest Sales Day: {worst_day}")
else:
    print(f"\n--- Overall Business Insights (from Data) ---")
    print(f"• 💰 Best Selling Menu: {best_menu} (Based on total historical revenue)")
    print(f"• 🚀 Highest Sales Day: {best_day} (Based on total historical revenue)")
    print(f"• 📉 Lowest Sales Day: {worst_day} (Based on total historical revenue)")
    
    print(f"\n--- Model-Driven Insights (from AI) ---")
    
    # Get most predictable group
    top_group_df = group_metrics_df.iloc[0]
    top_group_name = top_group_df['Group']
    print(f"• 🎯 Most Predictable Group: {top_group_name} (R2: {top_group_df['R2']:.2f})")

    # Get feature importance for the most predictable group
    if top_group_name in all_models:
        try:
            fi_series = get_feature_importance(all_models[top_group_name], feature_cols)
            top_feature = fi_series.idxmax()
            print(f"• 🔑 Key Driver for {top_group_name}: '{top_feature}'")
        except Exception as e:
            print(f"Could not get feature importance for {top_group_name}: {e}")
            
    # Get feature importance for 'High_Sellers'
    if 'High_Sellers' in all_models:
        try:
            hs_fi = get_feature_importance(all_models['High_Sellers'], feature_cols)
            hs_top_feature = hs_fi.idxmax()
            print(f"• 📈 Key Driver for High Sellers: '{hs_top_feature}'")
        except Exception as e:
            print(f"Could not get feature importance for High_Sellers: {e}")

    # --- NEW: Get feature importance for 'Low_Sellers' ---
    if 'Low_Sellers' in all_models:
        try:
            ls_fi = get_feature_importance(all_models['Low_Sellers'], feature_cols)
            ls_top_feature = ls_fi.idxmax()
            print(f"• 📊 Key Driver for Low Sellers: '{ls_top_feature}'")
        except Exception as e:
            print(f"Could not get feature importance for Low_Sellers: {e}")
    
    # --- UPDATED: Recommendations with "Why" ---
    print("\n--- 💡 Recommended Strategies ---")
    print(f"• 📅 Staffing: Prepare for high traffic on {best_day}s and on Holidays, as these are historically your busiest times.")
    print(f"• 🏷️ Promotions: Consider running promotions on {worst_day}s to boost sales, as this is your slowest day of the week.")
    print(f"• 📦 Inventory: Ensure you are well-stocked on '{best_menu}' and other 'High_Sellers' items, especially when the model's key drivers (like 'sale_last_week') are high.")
    
    # --- NEW: Disclaimer ---
    print("\n--- ⚠️ AI Disclaimer ---")
    print("These insights and recommendations are generated by an AI model based on historical data.")
    print("They are intended as suggestions, not commands. Please use your own business judgment")
    print("and expertise when making final decisions.")

print("\n--- Recommendation summary complete! ---")