from pathlib import Path
from time import perf_counter

from catboost import CatBoostRegressor
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
STATIONS = ("КС-15", "КС-16", "КС-17", "КС-19")
PRESSURES = ("P_in", "P_out")
LAGS = (0, 1, 2, 24, 48)
VALIDATION_START = pd.Timestamp("2023-02-06")
TEST_START = pd.Timestamp("2023-09-13")
MODEL_DIR = DATA_DIR.parent / "models"

FEATURE_COLUMNS = ["station", "hour", "day", "day_of_week", "week", "month", "year"]
FEATURE_COLUMNS += [
    f"{pressure}_lag_{lag}" for pressure in PRESSURES for lag in LAGS
]

def load_station(station):
    path = DATA_DIR / f"{station}P_in_out.csv"
    data = pd.read_csv(
        path,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        usecols=["DateTime", "P_in", "P_out"],
        parse_dates=["DateTime"],
    )
    data = data.drop_duplicates("DateTime", keep="last")
    return data.sort_values("DateTime").reset_index(drop=True)

def make_hourly(data):
    hourly = data.set_index("DateTime").asfreq("h")

    for name in PRESSURES:
        values = hourly[name].where(hourly[name] > 0)
        hourly[f"{name}_observed"] = values.notna()

        midpoints = (values.shift(1) + values.shift(-1)) / 2
        hourly[name] = values.fillna(midpoints)

    return hourly

def make_day_features(data, station, day):
    day = pd.Timestamp(day).normalize()
    cutoff = day - pd.Timedelta(hours=2)
    start = cutoff - pd.Timedelta(hours=max(LAGS))

    window = data.loc[data["DateTime"].between(start, cutoff)]
    history_index = pd.date_range(start, cutoff, freq="h")
    history = make_hourly(window).reindex(history_index)

    if history[list(PRESSURES)].isna().any().any():
        return None

    hours = pd.date_range(day, periods=24, freq="h", name="DateTime")
    features = pd.DataFrame(index=hours)
    features["station"] = pd.Series(station, index=hours, dtype=object)
    features["hour"] = hours.hour
    features["day"] = hours.day
    features["day_of_week"] = hours.day_of_week
    features["week"] = hours.isocalendar().week.to_numpy(dtype=int)
    features["month"] = hours.month
    features["year"] = hours.year

    for name in PRESSURES:
        for lag in LAGS:
            features[f"{name}_lag_{lag}"] = history[name].iloc[-1 - lag]

    return features

def build_station_examples(station):
    data = load_station(station)
    dates = data["DateTime"]

    train = data.loc[dates < VALIDATION_START]
    validation = data.loc[(dates >= VALIDATION_START) & (dates < TEST_START)]
    test = data.loc[dates >= TEST_START]
    actual = pd.concat([make_hourly(part) for part in (train, validation, test)])

    days = pd.date_range(dates.min().normalize(), dates.max().normalize(), freq="D")
    blocks = []

    for day in days:
        features = make_day_features(data, station, day)
        if features is not None:
            blocks.append(features)

    examples = pd.concat(blocks).join(actual)
    for name in PRESSURES:
        column = f"{name}_observed"
        examples[column] = examples[column].eq(True)

    return examples


def split_dataset(dataset):
    dates = dataset.index
    train = dataset.loc[dates < VALIDATION_START]
    validation = dataset.loc[(dates >= VALIDATION_START) & (dates < TEST_START)]
    test = dataset.loc[dates >= TEST_START]
    return train, validation, test

def fit_model(train, validation, target):
    base = f"{target}_lag_0"
    train = train.dropna(subset=[target])
    validation = validation.dropna(subset=[target])

    model = CatBoostRegressor(
        loss_function="MAE",
        iterations=400,
        depth=5,
        learning_rate=0.05,
        random_seed=42,
        thread_count=4,
        cat_features=["station"],
        allow_writing_files=False,
    )

    started = perf_counter()
    model.fit(
        train[FEATURE_COLUMNS],
        train[target] - train[base],
        eval_set=(validation[FEATURE_COLUMNS], validation[target] - validation[base]),
        early_stopping_rounds=30,
        use_best_model=True,
        verbose=50,
    )
    elapsed = perf_counter() - started
    print(f"{target}: сохранено деревьев {model.tree_count_}, обучение {elapsed:.1f} с")
    return model


def predict_pressure(model, features, target):
    last_pressure = features[f"{target}_lag_0"].to_numpy()
    correction = model.predict(features[FEATURE_COLUMNS])
    return last_pressure + correction


def percentage_error(actual, prediction):
    return 100 * (actual - prediction).abs() / actual.abs()


def evaluate(model, part, split, target):
    rows = part.dropna(subset=[target]).copy()
    rows["model_ape"] = percentage_error(
        rows[target], predict_pressure(model, rows, target)
    )
    rows["baseline_ape"] = percentage_error(rows[target], rows[f"{target}_lag_0"])

    results = []
    for station, group in rows.groupby("station"):
        observed = group.loc[group[f"{target}_observed"]]
        for grid, sample in (("hourly", group), ("observed", observed)):
            results.append({
                "split": split,
                "station": station,
                "target": target,
                "grid": grid,
                "points": len(sample),
                "model_mape": sample["model_ape"].mean(),
                "baseline_mape": sample["baseline_ape"].mean(),
            })

    return results

if __name__ == "__main__":
    dataset = pd.concat([build_station_examples(station) for station in STATIONS])
    train, validation, test = split_dataset(dataset)
    MODEL_DIR.mkdir(exist_ok=True)

    results = []
    for target in PRESSURES:
        model = fit_model(train, validation, target)
        model.save_model(str(MODEL_DIR / f"{target.lower()}.cbm"))

        for split, part in (("Train", train), ("Validation", validation), ("Test", test)):
            results.extend(evaluate(model, part, split, target))

    metrics = pd.DataFrame(results)
    metrics.to_csv(MODEL_DIR / "metrics.csv", index=False, encoding="utf-8-sig")

    test_metrics = metrics.loc[metrics["split"] == "Test"]
    print(test_metrics.round(3).to_string(index=False))

    hourly = test_metrics.loc[test_metrics["grid"] == "hourly"]
    mean_mape = (hourly["model_mape"] * hourly["points"]).sum() / hourly["points"].sum()
    print(f"Средняя почасовая MAPE на тесте: {mean_mape:.3f}%")

    passed = test_metrics["model_mape"].le(5).sum()
    print(f"Проверки MAPE <= 5%: {passed} из 16")