import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluation import forecast_models


def example_products(products: pd.DataFrame) -> pd.Series:
    examples = {}
    for group, part in products.groupby("group", observed=True):
        examples[group] = part.sort_values("activity").index[len(part) // 2]
    return pd.Series(examples, name="StockCode")


def plot_distributions(train: pd.DataFrame, products: pd.DataFrame) -> None:
    quantities = train[products.index].to_numpy().ravel()
    positive = quantities[quantities > 0]
    bins = np.geomspace(1, positive.max() + 1, 38)
    _, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    axes[0].hist(positive, bins=bins, color="#2056a6")
    axes[0].set(xscale="log", yscale="log", xlabel="Спрос за день, шт", ylabel="Товаро-дни")
    axes[0].set_title("Дни с продажами")
    axes[1].hist(1 - products["activity"], bins=np.linspace(0, 1, 21), color="#247a70")
    axes[1].set(xlim=(0, 1), xlabel="Доля нулевых дней", ylabel="Товары")
    axes[1].set_title("С первой продажи до конца train")
    plt.show()


def plot_training_examples(train: pd.DataFrame, examples: pd.Series) -> None:
    _, axes = plt.subplots(len(examples), 1, figsize=(10, 5.3), sharex=True, layout="constrained")
    for ax, (group, code) in zip(axes, examples.items()):
        series = train[code].tail(70)
        ax.bar(series.index, series, width=0.8, color="#2056a6")
        ax.set(title=f"{group}, {code}", ylabel="Шт")
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set_xlabel("Дата в train")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    plt.show()


def plot_forecasts(
    panel: pd.DataFrame, forecasts: pd.DataFrame, examples: pd.Series, origin: pd.Timestamp
) -> None:
    chosen = forecasts.loc[forecasts["origin"].eq(origin)]
    models = forecast_models(forecasts)
    fig, axes = plt.subplots(
        len(examples), len(models), figsize=(4 * len(models), 7.3),
        sharex=True, sharey="row", squeeze=False, layout="constrained",
    )
    for row, (group, code) in zip(axes, examples.items()):
        prior = panel.loc[panel.index < origin, code].tail(42)
        future = chosen.loc[chosen["stock_code"].eq(code)].sort_values("date")
        dates = future["date"]
        for ax, model in zip(row, models):
            ax.plot(prior.index, prior, color="#686f7b", label="История", lw=1.2)
            ax.fill_between(
                dates, future[f"{model}_p10"], future[f"{model}_p90"],
                color="#2056a6", alpha=0.2, label="P10-P90",
            )
            ax.plot(dates, future[f"{model}_p50"], color="#2056a6", lw=1.5, label="P50")
            ax.plot(dates, future["actual"], color="#151820", lw=1.3, marker=".", label="Факт")
            ax.axvline(origin, color="#7c8490", ls=":", lw=1)
            ax.grid(axis="y", alpha=0.18)
        row[0].set(ylabel=f"{group}\n{code}, шт", ylim=(0, None))
    for ax, label in zip(axes[0], models.values()):
        ax.set_title(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    fig.supxlabel("Дата")
    axes[-1, 0].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    plt.show()
