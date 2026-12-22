from time import perf_counter

import altair as alt
import pandas as pd
import streamlit as st
from catboost import CatBoostError, CatBoostRegressor

from train import (
    MODEL_DIR,
    PRESSURES,
    STATIONS,
    load_station,
    make_day_features,
    make_hourly,
    percentage_error,
    predict_pressure,
    split_dataset,
)

TITLES = {"P_in": "Входное давление", "P_out": "Выходное давление"}


@st.cache_resource
def load_model(target):
    path = MODEL_DIR / f"{target.lower()}.cbm"
    if not path.is_file():
        raise FileNotFoundError(path.name)

    model = CatBoostRegressor()
    model.load_model(str(path))
    return model


def build_forecast(data, station, day):
    features = make_day_features(data, station, day)
    if features is None:
        return None

    parts = split_dataset(data.set_index("DateTime"))
    actual = pd.concat([make_hourly(part.reset_index()) for part in parts])
    actual = actual.reindex(features.index)
    result = pd.DataFrame(index=features.index)

    for target in PRESSURES:
        prediction = predict_pressure(load_model(target), features, target)
        fact = actual[target]
        observed = actual[f"{target}_observed"].eq(True)

        result[f"{target} прогноз"] = prediction
        result[f"{target} факт"] = fact
        result[f"{target} ошибка, %"] = percentage_error(fact, prediction)

        source = f"{target} источник"
        result[source] = "Нет данных"
        result.loc[fact.notna(), source] = "Интерполяция"
        result.loc[observed, source] = "Замер"

    return result


def format_mape(value):
    return "Нет данных" if pd.isna(value) else f"{value:.2f} %"


def show_forecast(result):
    table = result.copy()
    table.index = table.index.strftime("%H:%M")
    table.index.name = "Время"

    fact_columns = [f"{target} факт" for target in PRESSURES]
    has_fact = table[fact_columns].notna().any().any()
    if not has_fact:
        st.info("На выбранную дату в файле нет фактических данных. Показан прогноз.")

    for target, panel in zip(PRESSURES, st.columns(2)):
        prediction = f"{target} прогноз"
        fact = f"{target} факт"

        with panel:
            st.subheader(TITLES[target])
            if table[fact].notna().any():
                errors = table[f"{target} ошибка, %"]
                observed = table[f"{target} источник"].eq("Замер")
                left, right = st.columns(2)
                left.metric("MAPE по часам", format_mape(errors.mean()))
                right.metric("MAPE по замерам", format_mape(errors.loc[observed].mean()))

            lines = table[[prediction, fact]].rename(
                columns={prediction: "Прогноз", fact: "Факт"}
            ).dropna(axis=1, how="all")
            low = float(lines.min().min())
            high = float(lines.max().max())
            margin = max(1.0, (high - low) * 0.1)

            plot = lines.reset_index().melt(
                id_vars="Время", var_name="Ряд", value_name="Давление"
            )
            series = lines.columns.tolist()
            chart = alt.Chart(plot).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("Время:O", sort=table.index.tolist()),
                y=alt.Y("Давление:Q", scale=alt.Scale(
                    domain=[low - margin, high + margin], nice=False, zero=False
                )),
                color=alt.Color(
                    "Ряд:N", title=None,
                    scale=alt.Scale(
                        domain=series,
                        range=["#006B4F", "#9C4A00"][:len(series)],
                    ),
                    legend=alt.Legend(symbolType="stroke"),
                ),
                strokeDash=alt.StrokeDash(
                    "Ряд:N", title=None,
                    scale=alt.Scale(
                        domain=series,
                        range=[[1, 0], [7, 4]][:len(series)],
                    ),
                    legend=alt.Legend(symbolType="stroke"),
                ),
                tooltip=["Время:O", "Ряд:N", alt.Tooltip("Давление:Q", format=".2f")],
            ).properties(height=260)
            st.altair_chart(chart, width="stretch")

    st.subheader("Почасовой прогноз")
    if not has_fact:
        table = table[[f"{target} прогноз" for target in PRESSURES]]
    st.dataframe(table.round(2), width="stretch")


def main():
    started = perf_counter()
    st.set_page_config(page_title="Прогноз давления КС", layout="wide")
    st.title("Планирование электропотребления")
    st.caption("Прогноз входного и выходного давления на сутки")

    left, right = st.columns(2)
    station = left.selectbox("Компрессорная станция", STATIONS)

    try:
        data = load_station(station)
    except (OSError, ValueError):
        st.error(f"Не удалось прочитать CSV для станции {station}.")
        return

    if data.empty:
        st.warning("В файле станции нет измерений.")
        return

    first_date = data["DateTime"].min().date()
    latest_date = data["DateTime"].max().normalize()
    default_date = (latest_date + pd.Timedelta(days=1)).date()
    day = right.date_input(
        "Дата прогноза",
        value=default_date,
        min_value=first_date,
        format="DD.MM.YYYY",
        key=f"day_{station}",
    )
    st.caption(f"Данные станции по {latest_date:%d.%m.%Y} включительно")

    if st.button("Спрогнозировать", type="primary"):
        try:
            result = build_forecast(data, station, day)
        except FileNotFoundError as error:
            st.error(f"Не найден файл модели {error}. Проверь папку models.")
            return
        except CatBoostError:
            st.error("Не удалось загрузить модель или выполнить прогноз.")
            return

        if result is None:
            st.warning("Для выбранной даты недостаточно истории давления.")
            return

        show_forecast(result)
        elapsed = perf_counter() - started
        st.caption(f"Подготовка ответа на сервере заняла {elapsed:.2f} с")


if __name__ == "__main__":
    main()