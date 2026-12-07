"""
ISM2411 Capstone — [cleaned_shipments] Analysis
Author: [Abigail Alvarez]
Date:   [12/01/2026]

Business Questions:
  1. [Which warehouse ships late most, and in which months?]
  2. [Which carrier has the best track record for on-time or early deliveries?]
  3. [Which carrier has the highest shipping costs?]

AI Disclosure: [Google AI was used to figure out how to download matplotlib and seaborn.
ChatGPT was used to assist with data cleaning, troubleshooting Python errors,
 verifying output and verifying if charts were setup correctly.
"""

import pandas as pd
import matplotlib.pyplot as plt

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_shipments.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without a ship date
df = df.dropna(subset=["ship_date"])

# Parse shipping dates and accommodate different date formats
df["ship_date"] = pd.to_datetime(
    df["ship_date"], format="mixed", errors="coerce"
)

# Remove remaining invalid dates because monthly analysis requires valid dates
df = df.dropna(subset=["ship_date"])

# Fix order_value: strip "$" and ",", convert to float
df["order_value"] = df["order_value"].str.replace("$", "", regex=False)
df["order_value"] = df["order_value"].str.replace(",", "", regex=False).astype(float)

# Exclude negative order values because they may represent
# returns, credits, or data entry errors
df = df[df["order_value"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["units"] != 9999]

# Fill missing units with median (low %, aggregate impact minimal)
df["units"] = df["units"].fillna(df["units"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Standardize carrier names so each carrier is grouped correctly
df["carrier"] = df["carrier"].str.strip().str.title()

# Remove extra spaces between words
df["carrier"] = df["carrier"].str.replace(r"\s+", " ", regex=True)

# Correct misspelled carrier names
df["carrier"] = df["carrier"].replace(
    {"Costal Express": "Coastal Express"}
)

# Remove dollar signs and commas from freight costs
df["freight_cost"] = df["freight_cost"].astype(str)
df["freight_cost"] = df["freight_cost"].str.replace("$", "", regex=False)
df["freight_cost"] = df["freight_cost"].str.replace(",", "", regex=False)

# Convert freight costs to numeric values for calculations
df["freight_cost"] = pd.to_numeric(df["freight_cost"], errors="coerce")

# Remove duplicates
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["order_value"]
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by warehouse:")
print(df.groupby("warehouse")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# [Which warehouse ships late most, and in which months?]

# Identify shipments that arrived after their promised delivery time
late_shipments = df[df["actual_days"] > df["promised_days"]]

# Count late shipments by warehouse
late_by_warehouse = late_shipments.groupby("warehouse").size()
print("\nLate shipments by warehouse:")
print(late_by_warehouse.sort_values(ascending=False))

# Count late shipments by warehouse and month
late_by_month = late_shipments.groupby(
    ["warehouse", "month"]
).size().unstack(fill_value=0)

print(late_by_month)

# Create line graph to compare monthly late shipment trends
plt.figure(figsize=(12, 6))

# Plot a separate line for each warehouse
for warehouse in late_by_month.index:
    plt.plot(
        late_by_month.columns,
        late_by_month.loc[warehouse],
        marker="o",
        linewidth=2,
        label=warehouse
    )

plt.title("Monthly Late Shipments by Warehouse")
plt.xlabel("Month")
plt.ylabel("Number of Late Shipments")

# Display month names instead of numbers
plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.legend(title="Warehouse")
plt.grid(axis="y", alpha=0.3)
plt.ylim(bottom=0)
plt.tight_layout()
plt.savefig("charts/late_shipments.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Dallas had the most late shipments overall at 301,
# with December at 53 and November at 40 having the highest counts.
# Meaning that the company should investigate the warehouses operations and staffing to fix issues that are causing the excessive amount of late deliveries.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# [Which carrier has the best track record for on-time or early deliveries?]

# Exclude missing delivery times because their status is unknown
delivery_data = df.dropna(
    subset=["actual_days", "promised_days"]
).copy()

# Determine whether shipments arrived on time or early
delivery_data["on_time"] = (
    delivery_data["actual_days"] <= delivery_data["promised_days"]
)

# Calculate successful delivery percentage for each carrier
on_time_rate = delivery_data.groupby("carrier")["on_time"].mean() * 100
on_time_rate = on_time_rate.sort_values(ascending=False)

print("\nOn-time or early delivery percentage by carrier:")
print(on_time_rate.round(2))

# Create bar chart
plt.figure(figsize=(10, 6))
on_time_rate.plot(kind="bar", color="green")

plt.title("On-Time or Early Delivery Percentage by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Successful Deliveries (%)")
plt.ylim(0, 100)
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("charts/on_time_delivery.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Coastal Express had the best delivery track record,
# with 92.48% of shipments arriving on time or early.
# Therefore this carrier is the most reliable for meeting promised delivery times and should be used for time sensitive shipments 
# becuase of their reliable track record. Gulf parcel had the lowest on time delivery rate compared to the other carriers and should not be used for extremly time sensitive shipments.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# [Which carrier has the highest shipping costs?]

# Exclude negative freight costs from standard shipping cost analysis
# Negative values may represent refunds, credits, or data errors
cost_data = df[df["freight_cost"] >= 0]

# Calculate average shipping cost by carrier
average_cost = cost_data.groupby("carrier")["freight_cost"].mean()
average_cost = average_cost.sort_values(ascending=False)

print("\nAverage shipping cost by carrier:")
print(average_cost.round(2))

# Create bar chart
plt.figure(figsize=(10, 6))
average_cost.plot(kind="bar", color="steelblue")

plt.title("Average Shipping Cost per Shipment by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Average Freight Cost (USD)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("charts/shipping_costs.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Coastal Express had the highest average shipping cost at $89.19 per shipment, while Gulf Parcel had the lowest.
# This means that Coastal Express is the most expensive carrier, and Gulf Parcel is the most cost-effective option for shipping.
# The company should consider if they want to spend more money on a carrier with a better track record or if they want to ship with a more cost effective carrier with a lower on-time delivery rate.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
