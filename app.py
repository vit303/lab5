from argparse import ArgumentParser

from dash import Dash, Input, Output, State, dash_table, dcc, html

from analysis_data import (
    BIKES, DATE_MAX, DATE_MIN, INSURANCE, SEASONS, anova, bike_summary,
    classification, cluster_results, factor_results, regression, select_bikes, select_rules,
)
from charts import METHODS, bike_figures, examples

app = Dash(__name__, title="ЛР 5 · Визуализация данных")
server = app.server
SEASON_OPTIONS = list(SEASONS.values())
CONFIG = {"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

CHOICES = {
    "correlation": [("Пирсон", "pearson"), ("Спирмен", "spearman")],
    "factor": [("После варимакса", "rotated"), ("До вращения", "raw")],
    "classification": [("Доли по истинным классам", "ratio"), ("Число объектов", "count")],
    "cluster": [("CLOPE", "clope"), ("k-modes", "kmodes")],
}


def labeled(label, component):
    return html.Div([html.P(label, className="label"), component])


def graphs(figures):
    return [dcc.Graph(figure=fig, config=CONFIG, className="chart") for fig in figures]


def fmt(n, decimals=0):
    return f"{n:,.{decimals}f}".replace(",", " ").replace(".", ",")


def describe(method, choice, count):
    if method == "descriptive":
        c = INSURANCE["charges"]
        return (f"Insurance, n = {len(c)}. Среднее {fmt(c.mean())}, медиана {fmt(c.median())}. "
                "Длинный правый хвост объясняет, почему среднее выше медианы.")
    if method == "correlation":
        kind = choice or "pearson"
        r = INSURANCE["age"].corr(INSURANCE["charges"], method=kind)
        return (f"Insurance. Связь возраста и расходов положительная, коэффициент {fmt(r, 3)}. "
                "Пирсон отражает линейную связь, Спирмен использует ранги и отражает монотонную связь.")
    if method == "regression":
        return (f"Insurance. МНК с возрастом, ИМТ, детьми, полом, курением и регионом. "
                f"R² на исходной выборке = {fmt(regression().rsquared, 3)}. "
                "Пунктир первого графика показывает идеальное совпадение. Структура облака остатков "
                "указывает на систематические ошибки модели.")
    if method == "anova":
        fisher, lev, welch = anova()
        return (f"Insurance. Обычный ANOVA даёт F = {fmt(fisher.statistic, 1)}. "
                f"Тест Левена даёт p = {lev.pvalue:.2e}. При неоднородных дисперсиях вывод проверен "
                f"двухвыборочным тестом Уэлча (t² = {fmt(welch.statistic**2, 1)}, p = {welch.pvalue:.2e}). "
                "Полоса в коробке показывает медиану, а тесты сравнивают средние.")
    if method == "factor":
        _, _, eig = factor_results()
        return (f"Vehicle. {int((eig > 1).sum())} компоненты имеют λ > 1 и объясняют "
                f"{eig[:4].sum()/eig.sum():.1%} суммарной дисперсии до вращения. "
                "Варимакс облегчает интерпретацию нагрузок. Цвет показывает знак, насыщенность показывает модуль.")
    if method == "classification":
        _, matrix, accuracy, f1, duplicates = classification()
        return (f"Dry Bean. Тестовая часть содержит {fmt(matrix.sum())} объектов. "
                f"Удалено полных повторов: {duplicates}. Accuracy = {accuracy:.3f}, macro-F1 = {f1:.3f}. "
                "Диагональ показывает правильные ответы. Для оценки полноты по каждому классу читайте доли по строкам.")
    if method == "cluster":
        data, ari = cluster_results()
        col = choice or "clope"
        return (f"Zoo, {len(data)} объектов. Число кластеров: {data[col].nunique()}. "
                f"ARI относительно биологических типов = {fmt(ari[col], 3)}. "
                "Цвет показывает известный биологический тип, а кластер определяется по признакам животного.")
    if method == "association":
        return (f"Zoo, 101 транзакция. Правил при выбранных порогах: {count}. "
                "Support измеряет частоту пары, confidence — условную вероятность следствия, "
                "lift — отношение confidence к базовой частоте следствия. Lift > 1 соответствует положительной связи.")
    return ("Seoul Bike. Линия показывает суточную динамику, сглаживание использует семь подряд "
            "наблюдаемых календарных дней. Тепловая карта показывает среднее число прокатов в каждом "
            "часе и дне недели. Для выбора произвольного периода используйте раздел «Велопрокат».")


app.layout = html.Main([
    html.Header([
        html.P("Лабораторная работа № 5", className="eyebrow"),
        html.H1("Визуализация данных"),
        html.P("Почасовой велопрокат Сеула и примеры для девяти методов анализа.", className="subtitle"),
    ], className="header"),
    dcc.Tabs(id="view", value="bikes", children=[
        dcc.Tab(label="Велопрокат", value="bikes"),
        dcc.Tab(label="Методы анализа", value="methods"),
    ]),
    html.Section(id="bike-panel", children=[
        html.Div([
            html.Div([html.H2("Велопрокат Сеула"), html.P("Данные с декабря 2017 по ноябрь 2018 года.")]),
            html.Button("Скачать выборку CSV", id="export", n_clicks=0),
            dcc.Download(id="download"),
        ], className="section-title"),
        html.Div([
            labeled("Период", dcc.DatePickerRange(
                id="dates", min_date_allowed=DATE_MIN, max_date_allowed=DATE_MAX,
                start_date=DATE_MIN, end_date=DATE_MAX, display_format="DD.MM.YYYY",
                minimum_nights=0, first_day_of_week=1,
            )),
            labeled("Сезоны", dcc.Dropdown(SEASON_OPTIONS, SEASON_OPTIONS, multi=True, id="seasons")),
            labeled("Праздники", dcc.Dropdown(
                [{"label": l, "value": v} for l, v in [
                    ("Все дни", "all"), ("Праздничные", "yes"), ("Непраздничные", "no"),
                ]], "all", clearable=False, id="holiday",
            )),
            labeled("Статус работы", dcc.Checklist(
                [{"label": "Только часы работы", "value": "open"}], ["open"], id="status",
            )),
            html.Button("Сбросить", id="reset", n_clicks=0, className="secondary"),
        ], className="filters"),
        html.P(id="selection", className="selection", role="status"),
        dcc.Loading(html.Div(id="metrics", className="metrics")),
        dcc.Loading(html.Div(id="bike-charts", className="grid")),
        html.P("Средние рассчитаны по выбранным часам. При включении закрытых часов их нулевые значения "
               "входят в среднее. Пропущенные фильтром дни оставляют разрывы в ряду. "
               "На диаграмме температуры каждая точка соответствует одному часу.", className="note"),
    ]),
    html.Section(id="method-panel", style={"display": "none"}, children=[
        html.Div([html.H2("Методы анализа"), html.P("Выберите способ визуализации и прочитайте результат.")],
                 className="section-title"),
        html.Div([
            labeled("Метод", dcc.Dropdown([{"label": label, "value": key} for key, label in METHODS.items()],
                                          "descriptive", clearable=False, id="method")),
            html.Div(labeled("Представление", dcc.Dropdown(id="choice", clearable=False)), id="choice-panel"),
            html.Div([
                labeled("Минимальный support", dcc.Slider(
                    .05, .50, .05, value=.10, marks={.05: "5%", .25: "25%", .50: "50%"}, id="support")),
                labeled("Минимальный confidence", dcc.Slider(
                    .50, 1, .05, value=.70, marks={.50: "50%", .75: "75%", 1: "100%"}, id="confidence")),
            ], id="thresholds", className="thresholds"),
        ], className="filters method-filters"),
        html.P(id="reading", className="note", role="status"),
        dcc.Loading(html.Div(id="method-charts", className="grid method-grid")),
        html.Div(id="rule-table"),
    ]),
    html.Footer("Источники данных: ЛР 1–4 · Python Dash и Plotly"),
])


@app.callback(Output("bike-panel", "style"), Output("method-panel", "style"), Input("view", "value"))
def switch_tab(view):
    return ({}, {"display": "none"}) if view == "bikes" else ({"display": "none"}, {})


@app.callback(
    Output("dates", "start_date"), Output("dates", "end_date"),
    Output("seasons", "value"), Output("holiday", "value"), Output("status", "value"),
    Input("reset", "n_clicks"), prevent_initial_call=True,
)
def reset_filters(_):
    return DATE_MIN, DATE_MAX, SEASON_OPTIONS, "all", ["open"]


@app.callback(
    Output("selection", "children"), Output("metrics", "children"),
    Output("bike-charts", "children"), Output("export", "disabled"),
    Input("dates", "start_date"), Input("dates", "end_date"), Input("seasons", "value"),
    Input("holiday", "value"), Input("status", "value"),
)
def update_bikes(start, end, seasons, holiday, status):
    bikes = select_bikes(start, end, seasons, holiday, "open" in status)
    s = bike_summary(bikes)
    values = (fmt(s["total"]), fmt(s["mean"], 1), f'{s["peak"]:02d}:00', fmt(s["days"])) if s["count"] else ("—",) * 4
    metrics = [html.Div([html.P(label), html.Strong(value)], className="metric") for label, value in zip(
        ("Всего прокатов", "Среднее за час", "Самый загруженный час", "Дней в выборке"), values,
    )]
    message = f'Часов в выборке: {fmt(s["count"])} из {fmt(len(BIKES))}.' if s["count"] else "По выбранным условиям записей нет."
    return message, metrics, graphs(bike_figures(bikes)), bikes.empty


@app.callback(
    Output("download", "data"), Input("export", "n_clicks"),
    State("dates", "start_date"), State("dates", "end_date"), State("seasons", "value"),
    State("holiday", "value"), State("status", "value"), prevent_initial_call=True,
)
def export_csv(_, start, end, seasons, holiday, status):
    bikes = select_bikes(start, end, seasons, holiday, "open" in status)
    return dcc.send_data_frame(bikes.to_csv, "seoul_bikes_filtered.csv", index=False, encoding="utf-8-sig")


@app.callback(
    Output("choice-panel", "style"), Output("choice", "options"), Output("choice", "value"),
    Output("thresholds", "style"), Input("method", "value"),
)
def method_controls(method):
    choices = CHOICES.get(method, [])
    return (
        {} if choices else {"display": "none"},
        [{"label": label, "value": value} for label, value in choices],
        choices[0][1] if choices else None,
        {} if method == "association" else {"display": "none"},
    )


@app.callback(
    Output("reading", "children"), Output("method-charts", "children"), Output("rule-table", "children"),
    Input("method", "value"), Input("choice", "value"),
    Input("support", "value"), Input("confidence", "value"),
)
def update_method(method, choice, support, confidence):
    options = dict((value, label) for label, value in CHOICES.get(method, []))
    if choice not in options:
        choice = next(iter(options), None)
    figures = examples(method, choice, support, confidence)
    count = 0
    table = None
    if method == "association":
        rules = select_rules(support, confidence).copy()
        count = len(rules)
        if count:
            rules = rules.round({"Support": 3, "Confidence": 3, "Lift": 3})
            table = dash_table.DataTable(
                data=rules.to_dict("records"),
                columns=[{"name": col, "id": col, "type": "numeric" if i > 1 else "text"}
                         for i, col in enumerate(rules.columns)],
                page_size=8, sort_action="native",
                style_table={"overflowX": "auto"},
                style_cell={"padding": "9px", "fontFamily": "inherit", "textAlign": "left"},
                style_header={"backgroundColor": "#e6f0ed", "fontWeight": "bold"},
            )
    return describe(method, choice, count), graphs(figures), table


if __name__ == "__main__":
    parser = ArgumentParser(description=app.title)
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    app.run(host="127.0.0.1", port=args.port, debug=False)
