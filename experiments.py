"""Единый протокол загрузки, отбора конфигураций и оценки на тесте."""
from dataclasses import dataclass
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
BANDS = [f"p{pos}_b{band}" for pos in range(1, 10) for band in range(1, 5)]
LAND_CLASSES = {1: "красная почва", 2: "хлопок", 3: "серая почва", 4: "влажная серая почва",
                5: "почва со стернёй", 7: "очень влажная серая почва"}
APARTMENT_NUMERIC = ["square_feet", "bedrooms", "bathrooms", "latitude", "longitude"]
APARTMENT_CATEGORY = ["state"]
RENT = "price"
VARIANTS = ["sklearn · базовый", "sklearn · выбранный по CV", "свой · базовый", "свой · с настройками CV"]


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    folds: list


@dataclass
class Spec:
    name: str
    features: str = "original"
    scale: bool = False
    log_target: bool = False
    params: dict | None = None


def apartment_groups(frame):
    location = frame[["latitude", "longitude"]]
    rounded = location.round(3).astype("string")
    coordinates = rounded["latitude"] + ":" + rounded["longitude"]
    city = frame["cityname"].fillna("").str.strip().str.casefold()
    state = frame["state"].fillna("").str.strip().str.upper()
    return coordinates.where(location.notna().all(axis=1), "missing:" + state + ":" + city)


def load_datasets():
    train, test = (
        pd.read_csv(ROOT / "data" / name, sep=r"\s+", names=[*BANDS, "class"])
        for name in ("sat.trn", "sat.tst")
    )
    X_train, X_test = train[BANDS], test[BANDS]
    y_train, y_test = train["class"], test["class"]
    folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(X_train, y_train))
    landsat = Split(X_train, X_test, y_train, y_test, folds)

    frame = pd.read_csv(ROOT / "data" / "apartments_10k.csv")
    groups = apartment_groups(frame)
    X = frame[[*APARTMENT_NUMERIC, *APARTMENT_CATEGORY, "amenities_count"]]
    X = X.assign(state=X["state"].fillna("unknown"))
    y = frame[RENT]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(X, y, groups))
    folds = list(GroupKFold(n_splits=3).split(X.iloc[train], y.iloc[train], groups.iloc[train]))
    apartments = Split(X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test], folds)
    return {"classification": landsat, "regression": apartments}


def make_features(task, X, mode):
    if task == "regression":
        featured = X.drop(columns="amenities_count")
        if mode == "engineered":
            featured = featured.assign(
                square_feet_per_bedroom=X["square_feet"] / X["bedrooms"].clip(lower=1),
                amenities_count=X["amenities_count"],
            )
        if mode == "log_area":
            featured = featured.assign(square_feet=np.log1p(X["square_feet"]))
        return featured
    if mode == "original":
        return X
    if mode == "unit":
        return X / 255.0
    pixels = X.to_numpy().reshape(len(X), 9, 4)
    center = X.loc[:, [f"p5_b{i}" for i in range(1, 5)]]
    # Центр описывает целевой пиксель, среднее и СКО сохраняют локальный контекст.
    values = np.column_stack((center, pixels.mean(axis=1), pixels.std(axis=1)))
    names = [f"{stat}_b{i}" for stat in ("center", "mean", "std") for i in range(1, 5)]
    return pd.DataFrame(values, columns=names, index=X.index)


def transformer(task, X, spec):
    numeric = StandardScaler() if spec.scale else "passthrough"
    if task == "classification":
        return Pipeline([("scale", numeric)])
    num_cols = [col for col in X if col not in APARTMENT_CATEGORY]
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", numeric)])
    return ColumnTransformer([
        ("numeric", numeric, num_cols),
        ("category", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), APARTMENT_CATEGORY),
    ])


def fit_predict(task, model, spec, X_train, y_train, X_test):
    X_train = make_features(task, X_train, spec.features)
    X_test = make_features(task, X_test, spec.features)
    preprocessing = transformer(task, X_train, spec)
    train = preprocessing.fit_transform(X_train)
    # Уровень, отсутствующий в train, кодируется нулями по настройке OneHotEncoder.
    with catch_warnings():
        filterwarnings("ignore", message="Found unknown categories in columns.*", category=UserWarning)
        test = preprocessing.transform(X_test)
    y_train = y_train.to_numpy()
    target = np.log1p(y_train) if spec.log_target else y_train
    prediction = model.fit(train, target).predict(test)
    if spec.log_target:
        return np.maximum(np.expm1(prediction), 0)
    return prediction


def metrics(task, actual, predicted):
    if task == "classification":
        return {"F1 macro": f1_score(actual, predicted, average="macro", zero_division=0),
                "Accuracy": accuracy_score(actual, predicted)}
    return {"MAE": mean_absolute_error(actual, predicted),
            "RMSE": root_mean_squared_error(actual, predicted), "R²": r2_score(actual, predicted)}


def choose(task, split, maker, specs):
    rows = []
    for spec in specs:
        scores = []
        for train, val in split.folds:
            prediction = fit_predict(
                task, maker(**(spec.params or {})), spec, split.X_train.iloc[train],
                split.y_train.iloc[train], split.X_train.iloc[val],
            )
            scores.append(metrics(task, split.y_train.iloc[val], prediction)[primary(task)])
        rows.append({"гипотеза": spec.name, "среднее": np.mean(scores),
                     "СКО": np.std(scores), "фолды": [round(float(s), 3) for s in scores],
                     "параметры": spec.params or {}})
    table = pd.DataFrame(rows)
    best = table["среднее"].idxmax() if task == "classification" else table["среднее"].idxmin()
    return specs[best], table


def primary(task):
    return "F1 macro" if task == "classification" else "MAE"


def evaluate(task, split, lib, own, base, selected):
    rows, predictions = [], {}
    for label, maker, spec in zip(VARIANTS, (lib, lib, own, own), (base, selected, base, selected), strict=True):
        predicted = fit_predict(
            task, maker(**(spec.params or {})), spec, split.X_train, split.y_train, split.X_test
        )
        rows.append({"версия": label, "конфигурация": spec.name,
                     **metrics(task, split.y_test, predicted)})
        predictions[label] = predicted
    return pd.DataFrame(rows), predictions


def differences(task, results, primary_only=False):
    values = results.set_index("версия")
    columns = [primary(task)] if primary_only else (
        ["F1 macro", "Accuracy"] if task == "classification" else ["MAE", "RMSE", "R²"]
    )
    return pd.DataFrame({
        "sklearn после CV − базовый sklearn": values.loc[VARIANTS[1], columns] - values.loc[VARIANTS[0], columns],
        "свой базовый − базовый sklearn": values.loc[VARIANTS[2], columns] - values.loc[VARIANTS[0], columns],
        "свой с настройками − sklearn после CV": values.loc[VARIANTS[3], columns] - values.loc[VARIANTS[1], columns],
    }).T.astype(float)
