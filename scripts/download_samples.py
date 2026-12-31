"""Generate reproducible benchmark sample datasets modeled on UCI Online Retail and Kaggle Sales Forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_benchmark_samples(output_dir: Path = Path("data/samples")) -> None:
    """Create realistic Excel and CSV benchmark datasets in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. UCI Online Retail-style Excel workbook (.xlsx)
    rng = np.random.default_rng(42)
    n_retail = 120
    products = [
        ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.55),
        ("71053", "WHITE METAL LANTERN", 3.39),
        ("84406B", "CREAM CUPID HEARTS COAT HANGER", 2.75),
        ("22423", "REGENCY CAKESTAND 3 TIER", 12.75),
        ("47566", "PARTY BUNTING", 4.95),
    ]
    rows = []
    dates = pd.date_range("2025-01-01", periods=n_retail, freq="2D")
    for i in range(n_retail):
        code, desc, price = products[i % len(products)]
        is_cancel = i % 25 == 0
        qty = -int(rng.integers(1, 5)) if is_cancel else int(rng.integers(2, 25))
        inv = f"C{536365 + i}" if is_cancel else str(536365 + i)
        cust_id = None if i % 5 == 0 else float(17850 + (i % 15))
        rows.append(
            {
                "InvoiceNo": inv,
                "StockCode": code,
                "Description": desc,
                "Quantity": qty,
                "InvoiceDate": dates[i],
                "UnitPrice": price,
                "CustomerID": cust_id,
                "Country": "United Kingdom" if i % 4 != 0 else "Germany",
            }
        )
    # Add 3 exact duplicate rows
    rows.extend(rows[:3])
    retail_df = pd.DataFrame(rows)
    retail_df.to_excel(output_dir / "online_retail_sample.xlsx", index=False, engine="openpyxl")

    # 2. Sales Forecasting-style CSV (monthly trend + seasonality)
    fcst_dates = pd.date_range("2023-01-01", periods=36, freq="MS")
    fcst_rows = []
    categories = ["Technology", "Furniture", "Office Supplies"]
    regions = ["West", "East", "Central"]
    for idx, dt in enumerate(fcst_dates):
        base_sales = 12000.0 + idx * 450.0 + (idx % 4) * 300.0
        fcst_rows.append(
            {
                "Order Date": dt.strftime("%Y-%m-%d"),
                "Category": categories[idx % len(categories)],
                "Region": regions[idx % len(regions)],
                "Sales": round(base_sales, 2),
                "Quantity": int(40 + idx * 2),
                "Profit": round(base_sales * 0.18, 2),
            }
        )
    fcst_df = pd.DataFrame(fcst_rows)
    fcst_df.to_csv(output_dir / "sales_forecasting_sample.csv", index=False)


if __name__ == "__main__":
    generate_benchmark_samples()
    print("Benchmark samples generated in data/samples/")
