import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analysis_data import (
    BIKES, CHARGE_NAMES, INSURANCE, WEEKDAYS, anova, classification,
    cluster_results, daily_rentals, factor_results, regression, select_rules,
)

TEAL = "#006e68"
PALETTE = [TEAL, "#a84624", "#3b60a1", "#784590", "#8d6505", "#285b74", "#566b35"]
px.defaults.color_discrete_sequence = PALETTE
DIVERGING = [(0, "#3065a4"), (.5, "#f7f8f6"), (1, "#b04128")]
METHODS = {
    "descriptive": "Дескриптивный анализ",
    "correlation": "Корреляционный анализ",
    "regression": "Регрессионный анализ",
    "anova": "Дисперсионный анализ",
    "factor": "Факторный анализ",
    "classification": "Классификация",
    "cluster": "Кластеризация",
    "association": "Ассоциативные правила",
    "time": "Временные ряды",
}


def style(fig, title, x=None, y=None, height=355):
    fig.update_layout(
        title=dict(text=title, x=.025, font_size=16),
        xaxis_title=x, yaxis_title=y, template="plotly_white", height=height,
        font=dict(family="Arial, sans-serif", color="#16312e", size=13),
        margin=dict(l=62, r=28, t=55, b=55),
        legend=dict(title_text=""), hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(automargin=True, gridcolor="#e8efed")
    fig.update_yaxes(automargin=True, gridcolor="#e8efed")
    return fig


def empty(title, message="Выберите другой диапазон или измените фильтры."):
    fig = style(go.Figure(), title)
    fig.add_annotation(text=message, x=.5, y=.5, showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def matrix(values, x, y, title, xlabel, ylabel, *, mode="diverging", height=390, counts=None):
    if mode == "diverging":
        colors = dict(colorscale=DIVERGING, zmin=-1, zmax=1)
    else:
        colors = dict(colorscale="Teal", zmin=0)
        if mode == "percent":
            colors.update(zmax=1, colorbar=dict(tickformat=".0%"))
    fmt = ".0%" if mode == "percent" else ("d" if mode == "count" else ".2f")
    values = np.asarray(values)
    text = [[format(v, fmt) if np.isfinite(v) else "" for v in row] for row in values]
    hover = "%{y} → %{x}<br>Значение: %{text}"
    if counts is not None:
        hover += "<br>Число объектов: %{customdata}"
    fig = go.Figure(go.Heatmap(
        z=values, x=x, y=y, text=text, texttemplate="%{text}", customdata=counts,
        hovertemplate=hover + "<extra></extra>", **colors,
    ))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, xlabel, ylabel, height)


def timeline(bikes):
    daily = daily_rentals(bikes)
    fig = go.Figure()
    for col, label, color, width in [
        ("rentals", "За день", "#548883", 1.4),
        ("moving_average", "Среднее за 7 дней", "#9d3e1b", 2.6),
    ]:
        fig.add_scatter(x=daily["date"], y=daily[col], name=label, mode="lines",
                        line=dict(color=color, width=width), connectgaps=False,
                        hovertemplate="%{x|%d.%m.%Y}<br>%{y:,.0f} прокатов")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.01, x=1, xanchor="right"))
    return style(fig, "Динамика проката", "Дата", "Прокатов за день", 365)


def bike_figures(bikes):
    if bikes.empty:
        return [empty(title) for title in (
            "Динамика проката", "Недельный профиль", "Суточный профиль", "Эффект температуры",
        )]
    by_hour = bikes.groupby("hour")["rentals"].agg(["mean", "size"]).reset_index()
    profile = go.Figure(go.Bar(
        x=by_hour["hour"], y=by_hour["mean"], customdata=by_hour["size"], marker_color=TEAL,
        hovertemplate="%{x}:00<br>Среднее: %{y:,.1f}<br>Часов: %{customdata}<extra></extra>",
    ))
    profile.update_xaxes(dtick=3)
    heat = bikes.assign(weekday=bikes["date"].dt.dayofweek).pivot_table(
        index="weekday", columns="hour", values="rentals", aggfunc=["mean", "size"],
    )
    means = heat["mean"].reindex(index=range(7), columns=range(24))
    sizes = heat["size"].reindex(index=range(7), columns=range(24))
    weekly = style(go.Figure(go.Heatmap(
        z=means.to_numpy(), x=list(range(24)), y=WEEKDAYS, colorscale="Teal",
        zmin=0, customdata=sizes.to_numpy(),
        hovertemplate="%{y}, %{x}:00<br>Среднее: %{z:,.1f}<br>Часов: %{customdata}<extra></extra>",
    )), "Недельный профиль", "Час", "День недели")
    weekly.update_xaxes(dtick=3)
    weekly.update_yaxes(autorange="reversed")
    scatter = px.scatter(
        bikes, x="temperature", y="rentals", color="season", opacity=.42,
        hover_data={"timestamp": "|%d.%m.%Y %H:%M"}, render_mode="auto",
        labels={"temperature": "Температура, °C", "rentals": "Прокатов в час",
                "season": "Сезон", "timestamp": "Дата и час"},
        category_orders={"season": ["Зима", "Весна", "Лето", "Осень"]},
    )
    return [timeline(bikes), weekly, style(profile, "Суточный профиль", "Час", "Среднее за час"),
            style(scatter, "Температура и прокат", "Температура, °C", "Прокатов в час")]


def examples(method, choice=None, support=.10, confidence=.70):
    if method == "descriptive":
        fig = px.histogram(INSURANCE, x="charges", nbins=36, color_discrete_sequence=[TEAL])
        median = INSURANCE["charges"].median()
        fig.add_vline(x=median, line_dash="dash", line_color="#a84624",
                      annotation_text=f"Медиана {median:,.0f}")
        return [style(fig, "Распределение страховых расходов", "Расходы", "Число договоров")]
    if method == "correlation":
        kind = choice or "pearson"
        corr = INSURANCE[list(CHARGE_NAMES)].rename(columns=CHARGE_NAMES).corr(method=kind)
        label = "Пирсона" if kind == "pearson" else "Спирмена"
        return [matrix(corr, list(corr.columns), list(corr.index),
                       f"Коэффициенты {label}", "Признак", "Признак")]
    if method == "regression":
        model = regression()
        fitted = model.fittedvalues
        lo = min(INSURANCE["charges"].min(), fitted.min())
        hi = max(INSURANCE["charges"].max(), fitted.max())
        pred = px.scatter(x=fitted, y=INSURANCE["charges"], opacity=.35)
        pred.add_scatter(x=[lo, hi], y=[lo, hi], line=dict(color="#a84624", dash="dash"),
                         name="y = ŷ", mode="lines")
        resid = px.scatter(x=fitted, y=model.resid, opacity=.35)
        resid.add_hline(y=0, line_dash="dash", line_color="#a84624")
        return [style(pred, "Прогноз и факт", "Расчётные расходы", "Фактические расходы"),
                style(resid, "Диагностика остатков", "Расчётные расходы", "Расходы минус прогноз")]
    if method == "anova":
        groups = INSURANCE.assign(Курение=INSURANCE["smoker"].map({"yes": "Да", "no": "Нет"}))
        fig = px.box(groups, x="Курение", y="charges", color="Курение", points="outliers")
        fig.update_layout(showlegend=False)
        return [style(fig, "Расходы по группам курения", "Курение", "Страховые расходы")]
    if method == "factor":
        raw, rotated, eig = factor_results()
        table = raw if choice == "raw" else rotated
        scree = px.line(x=list(range(1, len(eig) + 1)), y=eig, markers=True)
        scree.add_hline(y=1, line_color="#a84624", line_dash="dash", annotation_text="Порог Кайзера")
        scree.update_xaxes(dtick=2)
        return [style(scree, "Каменистая осыпь", "Номер компоненты", "Собственное значение"),
                matrix(table, list(table.columns), list(table.index),
                       "Нагрузки до вращения" if choice == "raw" else "Нагрузки после варимакса",
                       "Фактор", "Признак", height=560)]
    if method == "classification":
        labels, counts, *_ = classification()
        normalized = choice != "count"
        values = counts / counts.sum(axis=1, keepdims=True) if normalized else counts
        title = "Ошибки классификации по долям внутри класса" if normalized else "Ошибки классификации по числу объектов"
        return [matrix(values, labels.tolist(), labels.tolist(), title,
                       "Предсказанный сорт", "Истинный сорт",
                       mode="percent" if normalized else "count", counts=counts if normalized else None,
                       height=440)]
    if method == "cluster":
        data, _ = cluster_results()
        col = choice or "clope"
        counts = pd.crosstab(data[col], data["тип"])
        label = "CLOPE" if col == "clope" else "k-modes"
        x = [f"Кластер {i}" for i in counts.index]
        fig = go.Figure()
        for i, group in enumerate(counts.columns):
            fig.add_bar(x=x, y=counts[group], name=group, marker_color=PALETTE[i])
        fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-.30))
        fig.update_xaxes(type="category")
        return [style(fig, f"Состав кластеров {label}", "Кластер", "Число животных", 450)]
    if method == "association":
        rules = select_rules(support, confidence)
        if rules.empty:
            return [empty("Карта ассоциативных правил", "При выбранных порогах правил нет.")]
        fig = px.scatter(
            rules, x="Support", y="Confidence", color="Lift", color_continuous_scale="Teal",
            custom_data=["Условие", "Следствие", "Lift"], opacity=.68,
        )
        fig.update_traces(marker=dict(size=10, line=dict(width=.6, color="#ffffff")),
                          hovertemplate="%{customdata[0]} → %{customdata[1]}<br>Support: %{x:.1%}"
                          "<br>Confidence: %{y:.1%}<br>Lift: %{customdata[2]:.2f}<extra></extra>")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        return [style(fig, "Карта ассоциативных правил", "Поддержка", "Достоверность")]
    bikes = BIKES.loc[BIKES["functioning"]]
    return bike_figures(bikes)[:2]
