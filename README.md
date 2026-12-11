# ДЗ 4. Вероятностный прогноз спроса

Дневной прогноз P10, P50 и P90 по товарам на 14 дней. Сравнение сезонного прогноза, MLP, GRU и авторегрессионной GRU с распределением для числа продаж

## Запуск

Выполним команды в корне репозитория с Python 3.12

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Откроем [forecast.ipynb](forecast.ipynb) и выполним ячейки сверху вниз. Ноутбук читает исходный архив UCI из `data/online_retail.zip`. Обучение и оценка идут на CPU

## Файлы

- [retail/](retail/) содержит загрузку данных, код моделей и оценку
- [config.json](config.json) задаёт даты разбиения и гиперпараметры
- [results/metrics.csv](results/metrics.csv) содержит метрики по группам и по всем товарам. Coverage записан как доля
- [results/forecasts.csv.gz](results/forecasts.csv.gz) содержит факт и квантили четырёх моделей. `origin` задаёт первый день 14-дневного окна, `date` задаёт день прогноза

Chen, D. (2015). UCI Machine Learning Repository. [Online Retail](https://doi.org/10.24432/C5BW33), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
