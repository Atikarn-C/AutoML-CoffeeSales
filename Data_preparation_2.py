# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import holidays
import json  # <-- ADDED IMPORT
import os    # <-- ADDED IMPORT (for the __main__ block)

if not hasattr(np, "NaN"):
    np.NaN = np.nan

# 1. Define required column names and their aliases
REQUIRED_CONCEPTS = {
    "date_col": {
        "display_name": "Date",
        "aliases": ["date", "timestamp", "order date", "datetime"]
    },
    "money_col": {
        "display_name": "Money",
        "aliases": ["money", "price", "total", "revenue", "amount"]
    },
    "item_col": {
        "display_name": "Coffee Name",
        "aliases": ["coffee_name", "menu_name", "item", "menu", "product"]
    }
}

# 2. Required date format
EXPECTED_DATE_FORMAT = "%Y-%m-%d"

# 3. Helper to find columns
def find_column_mappings(df_columns):
    """Finds column names (e.g., 'date', 'menu') from aliases."""
    column_map = {}
    missing = []
    
    # Map lowercased columns to original names
    df_cols_lower = {col.lower().strip(): col for col in df_columns}
    
    for concept, details in REQUIRED_CONCEPTS.items():
        found = False
        for alias in details["aliases"]:
            if alias in df_cols_lower:
                column_map[concept] = df_cols_lower[alias]
                found = True
                break
        if not found:
            missing.append(details["display_name"])
            
    return column_map, missing

# 4. Main Data Cleaning Function 
def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans raw CSV data."""
    df = df.copy()
    
    # Find columns
    column_map, missing = find_column_mappings(df.columns)
    if missing:
        raise ValueError(f"Error: Missing columns: {', '.join(missing)}")
    
    date_col = column_map["date_col"]
    money_col = column_map["money_col"]
    item_col = column_map["item_col"]

    # Clean Date (Strict)
    try:
        # Note: We parse *only the date*. Hourly analysis is not possible
        # unless this format is changed to include time.
        df[date_col] = pd.to_datetime(df[date_col], format=EXPECTED_DATE_FORMAT, errors="raise")
    except ValueError as e:
        print(f"--- FATAL DATE ERROR: Dates are not in '{EXPECTED_DATE_FORMAT}' format. ---")
        raise
    df = df.dropna(subset=[date_col])

    # Clean Money (More Robust)
    df[money_col] = (
        df[money_col]
        .astype(str)
        .str.replace(",", "", regex=False)  # Remove commas
        .str.strip()                        # Remove outer whitespace
        .str.strip('"')                     # Remove outer quotes
        .str.strip("'")                     # Remove outer single-quotes
        .str.strip()                        # Remove whitespace *inside* quotes
        .astype(float)
    )
    
    # Clean Item Name
    df[item_col] = df[item_col].astype(str).str.strip()

    # Rename columns to standard names
    df = df.rename(columns={
        date_col: "Date",
        money_col: "money",
        item_col: "coffee_name"
    })

    # Add utility columns
    if "Weekdaysort" not in df.columns:
        df["Weekdaysort"] = df["Date"].dt.weekday + 1  # 1–7 (Mon=1, Sun=7)
    if "Monthsort" not in df.columns:
        df["Monthsort"] = df["Date"].dt.month
        
    return df

# 5. Grouping Function
def build_daily_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Groups raw data by day and menu."""
    daily = (
        raw_df
        .groupby(["Date", "Weekdaysort", "Monthsort", "coffee_name"])
        .agg(
            Amount_of_Sale=("coffee_name", "count"),  # Total items per menu per day
            Total_Revenue=("money", "sum")            # Total revenue per menu per day
        )
        .reset_index()
    )
    daily = daily.rename(columns={
        "coffee_name": "Menu_Name",
        "Weekdaysort": "Weeksort"
    })
    return daily

# 6. Feature Engineering Function
def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Adds time-series and holiday features."""
    df = daily.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    
    # Get Thai holidays
    min_year = df["Date"].min().year
    max_year = df["Date"].max().year
    years_to_check = range(min_year, max_year + 1)
    
    try:
        th_holidays = holidays.TH(years=years_to_check)
    except TypeError:
        th_holidays = holidays.TH() 

    holiday_df = pd.DataFrame.from_dict(th_holidays, orient="index", columns=["Holiday_Name"])
    holiday_df.index = pd.to_datetime(holiday_df.index)

    # Sort by menu + date (important before shift)
    df = df.sort_values(["Menu_Name", "Date"])

    # day_number: Count from the first day
    first_day = df["Date"].min()
    df["day_number"] = (df["Date"] - first_day).dt.days

    # Lag features (yesterday's and last week's sales)
    df["sale_yesterday"] = df.groupby("Menu_Name")["Amount_of_Sale"].shift(1)
    df["sale_last_week"] = df.groupby("Menu_Name")["Amount_of_Sale"].shift(7)

    # Fill starting NaNs with 0
    df[["sale_yesterday", "sale_last_week"]] = df[["sale_yesterday", "sale_last_week"]].fillna(0)

    # Weekend feature
    df["is_weekend"] = df["Weeksort"].isin([6, 7]).astype(int)
    
    # Holiday feature
    df = df.join(holiday_df, on="Date")
    df["is_holiday"] = (~df["Holiday_Name"].isnull()).astype(int)
    df = df.drop(columns=["Holiday_Name"])

    return df

# 7. Main Pipeline Function (to be imported)
def get_prepared_data(csv_path: str) -> pd.DataFrame:
    """Runs the full data preparation pipeline."""
    print(f"Loading data from: {csv_path}")
    raw = pd.read_csv(csv_path)
    
    raw_clean = clean_raw_data(raw)
    
    # --- START: NEW INSIGHTS SECTION ---
    print("\n--- Generating Business Insights ---")
    
    # 1. Total sales per menu
    menu_summary = (
        raw_clean.groupby("coffee_name")["money"]
        .sum()
        .sort_values(ascending=False)
    )
    print("\nTotal Revenue per Menu (Top 5):")
    print(menu_summary.head(5))
    
    best_menu = menu_summary.idxmax()
    worst_menu = menu_summary.idxmin()
    best_menu_sales = menu_summary.max()
    print(f"Best Selling Menu: {best_menu} (Total: {best_menu_sales:.2f})")
    
    # 2. Weekday sales analysis (This was already here, now we capture the output)
    print("\n--- Analyzing Weekday Sales ---")
    best_day_str, worst_day_str = "N/A", "N/A"
    try:
        weekday_map = {
            1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu",
            5: "Fri", 6: "Sat", 7: "Sun"
        }
        
        weekday_sales = raw_clean.groupby("Weekdaysort")["money"].sum()
        weekday_sales.index = weekday_sales.index.map(weekday_map)

        best_day_str = weekday_sales.idxmax()
        worst_day_str = weekday_sales.idxmin()

        print(f"Best sales day (by total revenue): {best_day_str}")
        print(f"Worst sales day (by total revenue): {worst_day_str}")
    
    except Exception as e:
        print(f"Could not analyze weekday sales: {e}")

    # 3. Save insights to JSON
    print("\n--- Saving insights to summary_insight.json ---")
    insight_data = {
        "best_menu": best_menu,
        "best_menu_total_revenue": float(best_menu_sales),
        "worst_menu": worst_menu,
        "best_day_of_week": best_day_str,
        "worst_day_of_week": worst_day_str,
        "best_hour": "Not Available (Data is daily)",
        "worst_hour": "Not Available (Data is daily)",
        "info": f"Hourly analysis is not available due to date format '{EXPECTED_DATE_FORMAT}'."
    }

    try:
        with open("summary_insight.json", "w", encoding="utf-8") as f:
            json.dump(insight_data, f, indent=4, ensure_ascii=False)
        print("Successfully saved summary_insight.json")
    except Exception as e:
        print(f"Error saving summary_insight.json: {e}")
        
    # --- END: NEW INSIGHTS SECTION ---

    # --- Resume normal data preparation ---
    daily = build_daily_from_raw(raw_clean)
    daily_feat = add_features(daily)
    
    print("\n--- Creating Menu Groups ---")
    
    # 1. DEFINE YOUR GROUPS
    # !!! YOU MUST UPDATE THIS LIST with your real menu names !!!
    high_seller_list = [
        "Latte",
        "Americano",
        "Espresso",
        "Cappuccino",
        "Mocha"
    ]
    
    # Use the 'best_menu' we found, in case it wasn't in the manual list
    if best_menu not in high_seller_list:
        high_seller_list.append(best_menu)
        print(f"Note: Automatically added '{best_menu}' to High_Sellers group.")

    # 2. CREATE A 'Menu_Group' COLUMN
    daily_feat['Menu_Group'] = "Low_Sellers"
    daily_feat.loc[daily_feat['Menu_Name'].isin(high_seller_list), 'Menu_Group'] = "High_Sellers"

    print("Menu groups created:")
    print(daily_feat['Menu_Group'].value_counts())

    # --- Feature check ---
    expected_features = [
        "Weeksort", "Monthsort", "Menu_Name", "day_number",
        "sale_yesterday", "sale_last_week", "is_weekend", "is_holiday"
    ]
    
    all_columns_in_df = list(daily_feat.columns)
    
    all_found = True
    for feature in expected_features:
        if feature not in all_columns_in_df:
            print(f"[!! ERROR !!] '{feature}' is MISSING!")
            all_found = False

    if all_found:
        print("\n--- SUCCESS! ---")
        print("--- Data preparation complete! (All needed features exist) ---")
    else:
        print("\n--- ERROR! ---")
        print("Your script is NOT creating all the required features.")
    
    print("--- Data Preparation Complete ---")
    return daily_feat

# --- 8. Test Block ---
if __name__ == "__main__":
    
    # !!! UPDATE THIS PATH !!!
    raw_path = "00_Coffe_sales(1).csv" # Example
    
    if not raw_path or not os.path.exists(raw_path):
        print("--- TEST RUN SKIPPED ---")
        if raw_path:
            print(f"Could not find file at: {raw_path}")
        print(f"Please update the 'raw_path' variable in this file to test it.")
    else:
        try:
            data = get_prepared_data(raw_path)
            print("\n--- Test Run Successful ---")
            print(f"Data shape (row, column): {data.shape}")
            print("Columns:", data.columns.tolist())
            print(data.head())
        except Exception as e:
            print(f"\n--- Test Run FAILED: {e} ---")