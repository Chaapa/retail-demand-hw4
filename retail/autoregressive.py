from copy import deepcopy

import torch
from torch import nn
from torch.distributions import NegativeBinomial
from torch.nn import functional as F

import numpy as np
import pandas as pd


class AutoregressiveGRU(nn.Module):
    def __init__(
        self, features: int, context: int, period: int, horizon: int, width: int, likelihood: str
    ):
        super().__init__()
        self.context, self.period, self.horizon = context, period, horizon
        self.likelihood = likelihood
        self.encoder = nn.GRU(period, width, batch_first=True)
        self.initial_state = nn.Linear(width + features - context, width)
        self.decoder = nn.GRU(4, width, batch_first=True)
        self.head = nn.Linear(width, 3 if likelihood == "ZINB" else 2)
        angles = torch.arange(horizon, dtype=torch.float32) * (2 * torch.pi / 7)
        self.register_buffer("weekday_sin", torch.sin(angles))
        self.register_buffer("weekday_cos", torch.cos(angles))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        padded = F.pad(x[:, : self.context], ((-self.context) % self.period, 0))
        weeks = padded.reshape(len(x), -1, self.period)
        _, state = self.encoder(weeks)
        combined = torch.cat((state[-1], x[:, self.context :]), dim=-1)
        initial = torch.tanh(self.initial_state(combined)).unsqueeze(0)
        start_sin, start_cos = x[:, -2:-1], x[:, -1:]
        sin = start_sin * self.weekday_cos + start_cos * self.weekday_sin
        cos = start_cos * self.weekday_cos - start_sin * self.weekday_sin
        calendar = torch.stack((sin, cos), dim=-1)
        return initial, padded[:, -self.period :], calendar

    def distribution(
        self, hidden: torch.Tensor, scale: torch.Tensor
    ) -> tuple[NegativeBinomial, torch.Tensor | None]:
        params = self.head(hidden)
        mean = (F.softplus(params[..., 0]) + 1e-4) * scale
        shape = F.softplus(params[..., 1]) + 1e-4
        distribution = NegativeBinomial(shape, logits=mean.log() - shape.log(), validate_args=False)
        zero_logits = params[..., 2] if self.likelihood == "ZINB" else None
        return distribution, zero_logits

    def nll(self, x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        initial, recent_week, calendar = self.encode(x)
        history = torch.cat((recent_week, torch.log1p(y / scale)), dim=1)
        previous = history[:, self.period - 1 : -1]
        weekly_lag = history[:, : self.horizon]
        inputs = torch.cat((torch.stack((previous, weekly_lag), dim=-1), calendar), dim=-1)
        hidden, _ = self.decoder(inputs, initial)
        distribution, zero_logits = self.distribution(hidden, scale)
        log_prob = distribution.log_prob(y)
        if zero_logits is not None:
            log_prob = F.logsigmoid(-zero_logits) + log_prob
            log_prob = torch.where(
                y == 0, torch.logaddexp(F.logsigmoid(zero_logits), log_prob), log_prob
            )
        return -log_prob

    def sample(self, x: torch.Tensor, scale: torch.Tensor, paths: int) -> torch.Tensor:
        state, recent_week, calendar = self.encode(x)
        state = state.repeat_interleave(paths, dim=1)
        calendar = calendar.repeat_interleave(paths, dim=0)
        scale = scale.repeat_interleave(paths, dim=0)
        lags = list(recent_week.repeat_interleave(paths, dim=0).unbind(dim=1))
        previous = lags[-1]
        draws = []
        for day in range(self.horizon):
            step = torch.cat((previous[:, None], lags[day][:, None], calendar[:, day]), dim=-1)
            output, state = self.decoder(step[:, None], state)
            distribution, zero_logits = self.distribution(output, scale)
            count = distribution.sample()
            if zero_logits is not None:
                count = count.masked_fill(torch.rand_like(count) < zero_logits.sigmoid(), 0)
            previous = torch.log1p(count / scale).squeeze(-1)
            lags.append(previous)
            draws.append(count)
        return torch.cat(draws, dim=1).reshape(len(x), paths, self.horizon)


def fit_autoregressive(
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    config: dict,
) -> tuple[AutoregressiveGRU, pd.DataFrame]:
    settings = config["autoregressive"]
    torch.set_num_threads(config["threads"])
    inputs, counts, scales = (torch.from_numpy(array) for array in train)
    val_x, val_y, val_scale = (
        torch.from_numpy(array.reshape(-1, array.shape[-1])) for array in validation
    )
    batch_size = config["batch_size"]
    best_loss = np.inf
    log = []
    for likelihood in settings["likelihoods"]:
        torch.manual_seed(config["seed"])
        model = AutoregressiveGRU(
            inputs.shape[-1], config["context"], config["season"], config["horizon"],
            settings["width"], likelihood,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        best_candidate, best_epoch = np.inf, 0
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            for batch in torch.randperm(len(inputs)).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = model.nll(inputs[batch], counts[batch], scales[batch]).mean()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.inference_mode():
                val_loss = sum(
                    model.nll(x, y, scale).sum().item()
                    for x, y, scale in zip(
                        val_x.split(batch_size), val_y.split(batch_size), val_scale.split(batch_size)
                    )
                ) / val_y.numel()
            log.append({"likelihood": likelihood, "epoch": epoch, "val_nll": val_loss})
            if val_loss < best_candidate:
                best_candidate, best_epoch = val_loss, epoch
            if val_loss < best_loss:
                best_loss, best_model = val_loss, deepcopy(model)
            if epoch - best_epoch >= settings["patience"]:
                break
    return best_model, pd.DataFrame(log)


@torch.inference_mode()
def predict_autoregressive(
    model: AutoregressiveGRU, x: np.ndarray, scale: np.ndarray, config: dict
) -> np.ndarray:
    settings = config["autoregressive"]
    paths, batch_size = settings["sample_paths"], settings["sample_batch_size"]
    levels = torch.tensor(config["quantiles"], dtype=torch.float64)
    ranks = torch.ceil(levels * paths).long() - 1
    features = torch.from_numpy(x.reshape(-1, x.shape[-1]))
    scales = torch.from_numpy(scale.reshape(-1, 1))
    model.eval()
    predictions = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"] + 1)
        for x_batch, scale_batch in zip(features.split(batch_size), scales.split(batch_size)):
            draws = model.sample(x_batch, scale_batch, paths)
            quantiles = draws.sort(dim=1).values[:, ranks].transpose(1, 2)
            predictions.append(quantiles.numpy())
    return np.concatenate(predictions).reshape(*x.shape[:-1], model.horizon, len(ranks))
