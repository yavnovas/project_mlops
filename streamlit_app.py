from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st


PRICE = "price_gbp"
ACTUAL = "actual_price_gbp"
EXAMPLES = Path(__file__).with_name("examples") / "streamlit"


def positive_prices(values):
    values = values.str.replace(",", ".", regex=False)
    prices = pd.to_numeric(values, errors="coerce")
    return prices.where(prices.between(0, float("inf"), inclusive="neither"))


def read_predictions(file):
    separator = ";" if b";" in file.readline() else ","
    file.seek(0)
    data = pd.read_csv(file, sep=separator, encoding="utf-8-sig", dtype="string")
    if PRICE not in data:
        raise ValueError(f"В CSV нужен столбец {PRICE}")

    data[PRICE] = positive_prices(data[PRICE])
    data = data.dropna(subset=[PRICE]).copy()
    if data.empty:
        raise ValueError("В CSV нет корректных прогнозов")
    if ACTUAL in data:
        data[ACTUAL] = positive_prices(data[ACTUAL])
    return data


def show_results(samples):
    all_prices = []
    for data in samples.values():
        all_prices.append(data[PRICE])
    _, bins = pd.cut(pd.concat(all_prices), bins=10, retbins=True)

    statistics = []
    distribution = {}
    percentiles = pd.DataFrame(index=["P10", "P25", "P50", "P75", "P90"])

    for name, data in samples.items():
        prices = data[PRICE]
        row = {
            "Выборка": name,
            "Объектов": len(prices),
            "Среднее, £": prices.mean(),
            "Медиана, £": prices.median(),
        }
        if ACTUAL in data:
            errors = (prices - data[ACTUAL]).dropna()
            if not errors.empty:
                row["MAE, £"] = errors.abs().mean()
                row["RMSE, £"] = errors.pow(2).mean() ** 0.5
        statistics.append(row)

        intervals = pd.cut(prices, bins, include_lowest=True)
        distribution[name] = intervals.value_counts(normalize=True, sort=False) * 100
        percentiles[name] = prices.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).to_numpy()

    st.subheader("Статистика прогнозов")
    st.dataframe(pd.DataFrame(statistics).round(2), hide_index=True)

    st.subheader("Распределение прогнозов")
    histogram = pd.DataFrame(distribution)
    histogram.index = histogram.index.astype(str)
    st.bar_chart(
        histogram, x_label="Интервал цены, £", y_label="Доля объектов, %",
        sort=False, stack=False,
    )

    st.subheader("Перцентили прогнозов")
    st.line_chart(percentiles, x_label="Перцентиль", y_label="Цена за ночь, £")


def main():
    st.set_page_config(page_title="Прогнозы цен в Лондоне", layout="wide")
    st.title("Прогнозы цен в Лондоне")
    st.caption("Загрузите один CSV с price_gbp для анализа или два для сравнения")
    left, right = st.columns(2)
    baseline = left.file_uploader("Базовая выборка", type="csv")
    current = right.file_uploader("Новая выборка", type="csv")

    if baseline is None and current is None:
        st.caption("Показаны синтетические данные")
        baseline = BytesIO((EXAMPLES / "baseline.csv").read_bytes())
        current = BytesIO((EXAMPLES / "current.csv").read_bytes())

    samples = {}
    for name, file in (("Базовая выборка", baseline), ("Новая выборка", current)):
        if file is not None:
            try:
                samples[name] = read_predictions(file)
            except ValueError as error:
                st.error(f"{name} — {error}")

    if samples:
        show_results(samples)


if __name__ == "__main__":
    main()
