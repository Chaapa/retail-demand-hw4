from copy import deepcopy
from functools import partial

import torch
from torch import nn

import numpy as np
import pandas as pd

from .evaluation import pinball


def window_features(
    history: np.ndarray, weekday: int, summary_windows: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    scale = 1 + history.mean(axis=1, keepdims=True)
    normalized = history / scale
    features = [np.log1p(normalized)]
    for days in summary_windows:
        recent = normalized[:, -days:]
        features.extend(
            [
                np.log1p(recent.mean(axis=1, keepdims=True)),
                (recent > 0).mean(axis=1, dtype=np.float32, keepdims=True),
            ]
        )
    angle = weekday * (2 * np.pi / 7)
    calendar = np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)
    features.extend([np.log(scale), np.broadcast_to(calendar, (len(history), 2))])
    return np.concatenate(features, axis=1), scale


def training_window_data(
    train: np.ndarray, dates: pd.DatetimeIndex, first: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context, horizon = config["context"], config["horizon"]
    features, targets, scales = [], [], []
    for origin in range(context, train.shape[1] - horizon + 1, config["train_stride"]):
        started = first <= origin - context
        if not started.any():
            continue
        history = train[started, origin - context : origin]
        x, scale = window_features(history, dates[origin].weekday(), config["summary_windows"])
        features.append(x)
        targets.append(train[started, origin : origin + horizon])
        scales.append(scale)
    return np.concatenate(features), np.concatenate(targets), np.concatenate(scales)


def training_windows(
    train: np.ndarray, dates: pd.DatetimeIndex, first: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray]:
    features, targets, scale = training_window_data(train, dates, first, config)
    return features, targets / scale


def evaluation_windows(
    values: np.ndarray, dates: pd.DatetimeIndex, origins: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray]:
    context = config["context"]
    windows = [
        window_features(
            values[:, origin - context : origin],
            dates[origin].weekday(),
            config["summary_windows"],
        )
        for origin in origins
    ]
    features, scales = zip(*windows)
    return np.stack(features), np.stack(scales)


class QuantileMLP(nn.Module):
    def __init__(self, features: int, horizon: int, quantiles: int, width: int, dropout: float):
        super().__init__()
        self.horizon = horizon
        self.quantiles = quantiles
        self.layers = nn.Sequential(
            nn.Linear(features, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, horizon * quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prediction = self.layers(x).reshape(-1, self.horizon, self.quantiles)
        return torch.sort(prediction, dim=-1).values


class QuantileGRU(nn.Module):
    def __init__(
        self,
        features: int,
        horizon: int,
        quantiles: int,
        width: int,
        dropout: float,
        *,
        context: int,
        period: int,
    ):
        super().__init__()
        self.context = context
        self.period = period
        self.padding = (-context) % period
        self.horizon = horizon
        self.quantiles = quantiles
        self.encoder = nn.GRU(period, width, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(width + features - context, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, horizon * quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        history = nn.functional.pad(x[:, : self.context], (self.padding, 0))
        weeks = history.reshape(len(x), -1, self.period)
        _, state = self.encoder(weeks)
        features = torch.cat((state[-1], x[:, self.context :]), dim=-1)
        prediction = self.head(features).reshape(-1, self.horizon, self.quantiles)
        return torch.sort(prediction, dim=-1).values


@torch.inference_mode()
def predict(
    model: QuantileMLP | QuantileGRU, x: np.ndarray, scale: np.ndarray, batch_size: int
) -> np.ndarray:
    model.eval()
    features = torch.from_numpy(x.reshape(-1, x.shape[-1]))
    batches = [model(batch).numpy() for batch in features.split(batch_size)]
    normalized = np.concatenate(batches).reshape(*x.shape[:-1], model.horizon, model.quantiles)
    return np.maximum(0, normalized * scale[..., None])


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    scale_val: np.ndarray,
    y_val: np.ndarray,
    config: dict,
    architecture: str = "mlp",
) -> tuple[QuantileMLP | QuantileGRU, pd.DataFrame]:
    settings = config.get("models", {"mlp": config})[architecture]
    build_model = {
        "mlp": QuantileMLP,
        "gru": partial(QuantileGRU, context=config["context"], period=config["season"]),
    }[architecture]
    torch.set_num_threads(config["threads"])
    x_train = torch.from_numpy(x_train)
    y_train = torch.from_numpy(y_train)
    levels = np.array(config["quantiles"], dtype=np.float32)
    q = torch.from_numpy(levels)
    batch_size = config["batch_size"]
    best_score = np.inf
    history = []
    for number, parameters in enumerate(settings["candidates"], start=1):
        torch.manual_seed(config["seed"])
        model = build_model(x_train.shape[1], config["horizon"], len(levels), **parameters)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        best_candidate = np.inf
        best_epoch = 0
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            for batch in torch.randperm(len(x_train)).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                error = y_train[batch, :, None] - model(x_train[batch])
                loss = torch.maximum(q * error, (q - 1) * error).mean()
                loss.backward()
                optimizer.step()

            prediction = predict(model, x_val, scale_val, batch_size)
            val_loss = float(pinball(y_val, prediction, levels).mean())
            history.append({"candidate": number, **parameters, "epoch": epoch, "val_pinball": val_loss})
            if val_loss < best_candidate:
                best_candidate = val_loss
                best_epoch = epoch
            if val_loss < best_score:
                best_score = val_loss
                best_model = deepcopy(model)
            if epoch - best_epoch >= settings["patience"]:
                break
    return best_model, pd.DataFrame(history)
