from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).resolve().parent / "data"
SEASONS = {"Winter": "Зима", "Spring": "Весна", "Summer": "Лето", "Autumn": "Осень"}


def load_bikes():
    raw = pd.read_csv(DATA / "SeoulBikeData.csv", encoding="latin1")
    bikes = raw.rename(columns={
        "Date": "date", "Hour": "hour", "Rented Bike Count": "rentals",
        "Temperature(°C)": "temperature", "Humidity(%)": "humidity",
        "Rainfall(mm)": "rain", "Seasons": "season", "Holiday": "holiday",
        "Functioning Day": "functioning",
    })[["date", "hour", "rentals", "temperature", "humidity", "rain",
        "season", "holiday", "functioning"]].copy()
    bikes["date"] = pd.to_datetime(bikes["date"], format="%d/%m/%Y")
    bikes["timestamp"] = bikes["date"] + pd.to_timedelta(bikes["hour"], unit="h")
    if (bikes.isna().any().any() or bikes["timestamp"].duplicated().any()
            or not bikes["hour"].between(0, 23).all()
            or not bikes["rentals"].ge(0).all()
            or not bikes["season"].isin(SEASONS).all()
            or not bikes["holiday"].isin(["Holiday", "No Holiday"]).all()
            or not bikes["functioning"].isin(["Yes", "No"]).all()):
        raise ValueError("Исходный CSV содержит некорректные значения.")
    bikes["holiday"] = bikes["holiday"].eq("Holiday")
    bikes["functioning"] = bikes["functioning"].eq("Yes")
    bikes["season"] = bikes["season"].map(SEASONS)
    return bikes.sort_values("timestamp").reset_index(drop=True)


BIKES = load_bikes()
INSURANCE = pd.read_csv(DATA / "insurance.csv")
CHARGE_NAMES = {"age": "Возраст", "bmi": "ИМТ", "children": "Число детей", "charges": "Расходы"}
WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
DATE_MIN = BIKES["date"].min().date().isoformat()
DATE_MAX = BIKES["date"].max().date().isoformat()


def select_bikes(start, end, seasons, holiday="all", open_only=True):
    mask = BIKES["date"].between(start or DATE_MIN, end or DATE_MAX)
    mask &= BIKES["season"].isin(seasons or [])
    if holiday != "all":
        mask &= BIKES["holiday"].eq(holiday == "yes")
    if open_only:
        mask &= BIKES["functioning"]
    return BIKES.loc[mask]


def daily_rentals(bikes):
    totals = bikes.groupby("date")["rentals"].sum().asfreq("D")
    return pd.DataFrame({
        "rentals": totals,
        "moving_average": totals.rolling(7, min_periods=7).mean(),
    }).rename_axis("date").reset_index()


def bike_summary(bikes):
    hours = bikes.groupby("hour")["rentals"].mean()
    return {
        "total": int(bikes["rentals"].sum()),
        "count": len(bikes),
        "mean": bikes["rentals"].mean(),
        "days": bikes["date"].nunique(),
        "peak": int(hours.idxmax()) if not hours.empty else None,
    }


@dataclass(frozen=True)
class RegressionResult:
    fittedvalues: np.ndarray
    resid: np.ndarray
    rsquared: float


@lru_cache(maxsize=1)
def regression():
    numeric = INSURANCE[["age", "bmi", "children"]].to_numpy(dtype=float)
    categories = pd.get_dummies(
        INSURANCE[["sex", "smoker", "region"]], drop_first=True, dtype=float,
    ).to_numpy()
    x = np.column_stack((np.ones(len(numeric)), numeric, categories))
    y = INSURANCE["charges"].to_numpy()
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted = x @ coefficients
    error = y - fitted
    rsquared = 1 - (error @ error) / np.square(y - y.mean()).sum()
    return RegressionResult(fitted, error, float(rsquared))


@lru_cache(maxsize=1)
def anova():
    groups = [g["charges"].to_numpy() for _, g in INSURANCE.groupby("smoker")]
    fisher = stats.f_oneway(*groups)
    levene = stats.levene(*groups, center="median")
    welch = stats.ttest_ind(*groups, equal_var=False)
    return fisher, levene, welch


@lru_cache(maxsize=1)
def classification():
    raw = pd.read_csv(DATA / "dry_bean.csv")
    clean = raw.drop_duplicates()
    x = clean.drop(columns="Class")
    y = clean["Class"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.30, random_state=42, stratify=y,
    )
    model = DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=20, min_samples_split=40, random_state=42,
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    labels = model.classes_
    matrix = confusion_matrix(y_test, predicted, labels=labels)
    return labels, matrix, accuracy_score(y_test, predicted), f1_score(
        y_test, predicted, average="macro",
    ), len(raw) - len(clean)


@lru_cache(maxsize=1)
def factor_results():
    raw = pd.read_csv(DATA / "factor_loadings_raw.csv", index_col=0)
    rotated = pd.read_csv(DATA / "factor_loadings_rotated.csv", index_col=0)
    corr = pd.read_csv(DATA / "vehicle.csv").drop(columns="cls").corr()
    eigenvalues = np.linalg.eigvalsh(corr)[::-1]
    return raw, rotated, eigenvalues


@lru_cache(maxsize=1)
def cluster_results():
    data = pd.read_csv(DATA / "animals_clusters.csv")
    return data, {
        col: adjusted_rand_score(data["тип"], data[col])
        for col in ("clope", "kmodes")
    }


@lru_cache(maxsize=1)
def association_rules():
    items = pd.read_csv(DATA / "animals_transactions.csv")
    basket = pd.crosstab(items["transaction_id"], items["item"]).gt(0)
    # Правила из одного присутствующего признака в другой присутствующий признак.
    present = basket.loc[:, basket.columns.str.endswith("=да")]
    prevalence = present.mean()
    rows = []
    for left, right in permutations(present.columns, 2):
        support = (present[left] & present[right]).mean()
        if support > 0:
            confidence = support / prevalence[left]
            rows.append((left[:-3], right[:-3], support, confidence,
                         confidence / prevalence[right]))
    return pd.DataFrame(
        rows, columns=["Условие", "Следствие", "Support", "Confidence", "Lift"],
    ).sort_values(["Lift", "Support", "Условие", "Следствие"], ascending=[False, False, True, True])


def select_rules(support=.10, confidence=.70):
    rules = association_rules()
    return rules.loc[rules["Support"].ge(support) & rules["Confidence"].ge(confidence)]

