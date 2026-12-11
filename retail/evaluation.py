import numpy as np
import pandas as pd


MODELS = {"naive": "Seasonal naive", "mlp": "MLP", "gru": "GRU", "ar": "AR-GRU"}
QUANTILE_NAMES = ("p10", "p50", "p90")


def forecast_models(forecasts: pd.DataFrame) -> dict[str, str]:
    return {key: label for key, label in MODELS.items() if f"{key}_p50" in forecasts}


def pinball(actual: np.ndarray, prediction: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    error = actual[..., None] - prediction
    return np.maximum(quantiles * error, (quantiles - 1) * error)


def target_indices(origins: np.ndarray, horizon: int) -> np.ndarray:
    return origins[:, None] + np.arange(horizon)


def targets(values: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    return values[:, target_indices(origins, horizon)].transpose(1, 0, 2)


def seasonal_points(values: np.ndarray, origins: np.ndarray, config: dict) -> np.ndarray:
    period = config["season"]
    repeated_week = origins[:, None] - period + np.arange(config["horizon"]) % period
    return values[:, repeated_week].transpose(1, 0, 2)


def seasonal_residual_quantiles(train: np.ndarray, first: np.ndarray, config: dict) -> np.ndarray:
    period, horizon = config["season"], config["horizon"]
    origins = np.arange(period, train.shape[1] - horizon + 1)
    residuals = targets(train, origins, horizon) - seasonal_points(train, origins, config)
    residuals[origins[:, None] - period < first[None, :]] = np.nan
    return np.nanquantile(residuals, config["quantiles"], axis=0).transpose(1, 2, 0)


def forecast_table(
    dates: pd.DatetimeIndex,
    origins: np.ndarray,
    products: pd.DataFrame,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    horizon = actual.shape[-1]
    shape = actual.shape
    table = pd.DataFrame(
        {
            "origin": np.broadcast_to(dates[origins].to_numpy()[:, None, None], shape).ravel(),
            "date": np.broadcast_to(dates.to_numpy()[target_indices(origins, horizon)][:, None, :], shape).ravel(),
            "stock_code": np.broadcast_to(products.index.to_numpy()[None, :, None], shape).ravel(),
            "group": np.broadcast_to(products["group"].to_numpy()[None, :, None], shape).ravel(),
            "actual": actual.ravel().astype("int64"),
        }
    )
    for model, prediction in forecasts.items():
        for index, name in enumerate(QUANTILE_NAMES):
            table[f"{model}_{name}"] = prediction[..., index].ravel().astype("float64").round(6)
    return table


def score_table(forecasts: pd.DataFrame, quantiles: np.ndarray, groups: list[str]) -> pd.DataFrame:
    rows = []
    models = forecast_models(forecasts)
    cohorts = [("Все", forecasts)] + [
        (group, forecasts.loc[forecasts["group"].eq(group)]) for group in groups
    ]
    for group, part in cohorts:
        actual = part["actual"].to_numpy()
        for model, name in models.items():
            prediction = part[[f"{model}_{q}" for q in QUANTILE_NAMES]].to_numpy()
            low, middle, high = prediction.T
            losses = pinball(actual, prediction, quantiles).mean(axis=0)
            rows.append(
                {
                    "group": group,
                    "model": name,
                    "products": part["stock_code"].nunique(),
                    "observations": len(part),
                    "mae": np.abs(actual - middle).mean(),
                    "pinball_p10": losses[0],
                    "pinball_p50": losses[1],
                    "pinball_p90": losses[2],
                    "coverage": ((low <= actual) & (actual <= high)).mean(),
                    "mean_width": (high - low).mean(),
                }
            )
    return pd.DataFrame(rows)


def spike_table(forecasts: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    threshold = train.where(train > 0).quantile(0.95)
    spikes = forecasts["actual"] > forecasts["stock_code"].map(threshold)
    sold = forecasts["actual"].gt(0)
    rows = []
    for model, label in forecast_models(forecasts).items():
        above = forecasts["actual"].gt(forecasts[f"{model}_p90"])
        below = forecasts["actual"].lt(forecasts[f"{model}_p10"])
        rows.append(
            {
                "Модель": label,
                "Дней с продажами": int(sold.sum()),
                "Coverage при продажах": (~(above | below))[sold].mean(),
                "Всплесков": int(spikes.sum()),
                "Доля всплесков выше P90": above[spikes].mean(),
            }
        )
    return pd.DataFrame(rows)
