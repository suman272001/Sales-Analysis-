"""Section 2: Mobile Sales - answers to 10 questions.
Needs: pip install pandas openpyxl
Run:   python mobile_sales.py   (keep Mobile_Sales.xlsx in the same folder)
"""
import numpy as np
import pandas as pd

FILE = "Mobile_Sales.xlsx"
pd.set_option("display.width", 200)

def show(title, table):
    print(f"\n=== {title} ===")
    print(table.round(2).to_string())

def scale(s):                       # 0 = lowest, 1 = highest
    return (s - s.min()) / (s.max() - s.min())

# ---------------- Cleaning ----------------
raw = pd.read_excel(FILE)
d = raw.drop_duplicates(subset=raw.columns[:10]).copy()
for c in ["Brands", "Models", "Colors"]:
    d[c] = d[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

# Same model written with different capitals counts once
d["Key"] = d.Models.str.upper()
names = d.groupby(["Brands", "Key"]).Models.agg(lambda s: s.value_counts().index[0])
d["Model"] = [names[(b, k)] for b, k in zip(d.Brands, d.Key)]

d["RAM"] = pd.to_numeric(d.Memory, errors="coerce").replace({512: 0.5, 768: 0.75})  # MB to GB
d["GB"] = d.Storage.where(~((d.Storage == 1) & (d["Selling Price"] > 50000)), 1024)  # 1 TB
d["Price"] = d["Selling Price"]
d["Disc"] = d.Discount.where(d.Discount >= 0)               # ignore negative discount
d["DiscPct"] = d.Disc / d["Original Price"] * 100

# Rows with believable specifications (used in Q6, Q8, Q9, Q10)
spec = d[d.RAM.isin([0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 18])
         & d.GB.isin([4, 8, 16, 32, 64, 128, 256, 512, 1024])
         & (d.RAM <= d.GB) & ~((d.RAM == 16) & (d.Price < 10000))]
spec = spec[~((spec.Price < 4000) & ((spec.RAM >= 3) | (spec.GB >= 32)))].copy()

brands = d.groupby("Brands").agg(
    Models=("Key", "nunique"), Listings=("Key", "size"), AvgPrice=("Price", "mean"),
    AvgDiscount=("Disc", "mean"), AvgDiscPct=("DiscPct", "mean"),
    AvgRating=("Rating", "mean"))

# ---------------- Questions ----------------
show("Q1. Brands with most models",
     brands.sort_values("Models", ascending=False).head(10)[["Models", "Listings"]])

top = (d.sort_values(["Price", "Rating"], ascending=False)
       .drop_duplicates(["Brands", "Key"]))
show("Q2. Top 10 models by selling price",
     top.head(10)[["Brands", "Model", "RAM", "GB", "Price"]])

show("Q3. Average selling price by brand",
     brands[["AvgPrice"]].sort_values("AvgPrice", ascending=False))

show("Q4. Average discount by brand",
     brands[["AvgDiscount", "AvgDiscPct"]].sort_values("AvgDiscount", ascending=False))

show("Q5. Highest rated brands",
     brands.sort_values("AvgRating", ascending=False)
     .head(8)[["AvgRating", "AvgPrice", "Listings"]])

show("Q6. Storage vs selling price", spec.groupby("GB").agg(
    Listings=("Price", "size"), AvgPrice=("Price", "mean"),
    MedianPrice=("Price", "median")))

disc = (d.sort_values(["Disc", "DiscPct"], ascending=False)
        .drop_duplicates(["Brands", "Key"]))
show("Q7. Largest discounts",
     disc.head(10)[["Brands", "Model", "Original Price", "Price", "Disc", "DiscPct"]])

# Q8: half rating, half low price (log scale)
c = spec.groupby(["RAM", "GB"], as_index=False).agg(
    Listings=("Price", "size"), MedianPrice=("Price", "median"), Rating=("Rating", "mean"))
c = c[c.Listings >= 30].copy()
c["Score"] = 100 * (0.5 * scale(c.Rating) + 0.5 * (1 - scale(np.log(c.MedianPrice))))
show("Q8. Best RAM / storage combinations",
     c.sort_values("Score", ascending=False).head(8))

# Q9: value score
v = spec.groupby(["Brands", "Model", "RAM", "GB"], as_index=False).agg(
    Price=("Price", "median"), DiscPct=("DiscPct", "mean"),
    Rating=("Rating", "mean"), Listings=("Price", "size")).fillna({"DiscPct": 0})
v["Score"] = 100 * (0.35 * scale(v.Rating) + 0.25 * (1 - scale(np.log(v.Price)))
                    + 0.10 * scale(v.DiscPct) + 0.15 * scale(np.log2(v.RAM))
                    + 0.15 * scale(np.log2(v.GB)))
show("Q9. Top 10 value-for-money mobiles",
     v.sort_values("Score", ascending=False)
     .drop_duplicates(["Brands", "Model"]).head(10))

# Q10: the file has no "Good Product" column, so it is defined from the rating
factors = ["Price", "Original Price", "Disc", "DiscPct", "RAM", "GB"]
for cutoff in (4.3, 4.5):
    s = spec.dropna(subset=["Disc"]).copy()
    s["Good"] = (s.Rating >= cutoff).astype(int)
    result = pd.DataFrame({
        "Pearson": [s[f].corr(s.Good) for f in factors],
        "Spearman": [s[f].rank().corr(s.Good.rank()) for f in factors]}, index=factors)
    show(f"Q10. Good Product = rating >= {cutoff} ({s.Good.mean():.0%} qualify)", result)
    show("Averages (0 = other, 1 = good)", s.groupby("Good")[factors].mean().T)
