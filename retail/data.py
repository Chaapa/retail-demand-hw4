from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


GROUPS = ["Редкие", "Умеренные", "Регулярные"]


def load_panel(data_dir: Path, config: dict) -> tuple[pd.DataFrame, pd.Series]:
    columns = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"]
    with ZipFile(data_dir / "online_retail.zip") as archive:
        raw = pd.read_excel(
            BytesIO(archive.read("Online Retail.xlsx")),
            usecols=columns,
            dtype={"InvoiceNo": "string", "StockCode": "string"},
            engine="openpyxl",
        )

    start = pd.Timestamp(config["start"])
    end = pd.Timestamp(config["test_end"])
    complete = raw.dropna(subset=columns)
    sale = (
        ~complete["InvoiceNo"].str.strip().str.upper().str.startswith("C")
        & complete["Quantity"].gt(0)
        & complete["UnitPrice"].gt(0)
    )
    sales = complete.loc[sale, ["StockCode", "Quantity", "InvoiceDate"]].copy()
    sales["StockCode"] = sales["StockCode"].str.strip().str.upper()
    products = sales[sales["StockCode"].str.fullmatch(r"[0-9]{5}[A-Z]*")]
    kept = products.loc[products["InvoiceDate"].between(start, end, inclusive="left")].copy()
    kept["date"] = kept["InvoiceDate"].dt.normalize()
    dates = pd.date_range(start, end, inclusive="left", name="date")
    panel = (
        kept.groupby(["date", "StockCode"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .reindex(dates, fill_value=0)
        .astype("int64")
    )
    counts = pd.Series(
        {
            "Строки в источнике": len(raw),
            "С нужными полями": len(complete),
            "Положительные продажи": len(sales),
            "С товарными кодами": len(products),
            "В выбранных датах": len(kept),
        },
        name="Строк",
    )
    return panel, counts


def select_products(train: pd.DataFrame, config: dict) -> pd.DataFrame:
    sold = train.to_numpy() > 0
    selling_days = sold.sum(axis=0)
    first = sold.argmax(axis=0)
    first[selling_days == 0] = len(train)
    age = len(train) - first
    eligible = (age >= config["min_history"]) & (selling_days >= config["min_selling_days"])
    selected = train.columns[eligible]
    age = age[eligible]
    selling_days = selling_days[eligible]
    activity = selling_days / age
    groups = pd.cut(
        activity,
        bins=[0, *config["activity_cutoffs"], np.inf],
        labels=GROUPS,
        right=False,
        ordered=True,
    )
    return pd.DataFrame(
        {
            "first_index": first[eligible],
            "train_days": age,
            "selling_days": selling_days,
            "activity": activity,
            "mean_daily": train[selected].sum().to_numpy() / age,
            "group": groups,
        },
        index=selected,
    )
