"""Chapter 6: cleaning and summarising a CSV with pandas. Run: python ch06_data_apis/sales_clean.py"""
import io
import pandas as pd

RAW = """city,price,qty
Karachi,10,3
karachi ,12,1
Lahore,,2
Lahore,8,5
Islamabad,20,1
"""

df = pd.read_csv(io.StringIO(RAW))
df.info()
df["city"] = df["city"].str.strip().str.title()          # fix inconsistent spelling
df = df.dropna(subset=["price"])                         # remove rows with no price
df["revenue"] = df["price"] * df["qty"]
print(df.groupby("city")["revenue"].sum().sort_values(ascending=False))
