import dash
from dash import html, dcc, dash_table
from dash.dependencies import Input, Output, State
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import dash_bootstrap_components as dbc

# ================= APP =================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.MORPH],
    suppress_callback_exceptions=True
)

app.title = "Azure VM Auto-Scaling Predictor"

# ================= LOAD DATA =================
df = pd.read_csv("data/VM_Usage_data.csv")

model_data = joblib.load("models/scaling_model.pkl")
model = model_data["model"]
label_encoder = model_data["label_encoder"]
features = model_data["features"]

# ================= HEADER =================
header = dbc.Card(
    dbc.CardBody([
        html.H2("Azure VM Auto-Scaling Predictor", className="text-primary"),
        html.P("FLAML AutoML Based Cloud Resource Management",
               className="text-muted")
    ]),
    className="mb-3"
)

# ================= TABS =================
tabs = dbc.Tabs(
    [
        dbc.Tab(label="Predict Scaling", tab_id="predict"),
        dbc.Tab(label="Data Analytics", tab_id="analytics"),
        dbc.Tab(label="FLAML Performance", tab_id="performance"),
    ],
    id="tabs",
    active_tab="predict"
)

# ================= PREDICTION CARD =================
prediction_card = dbc.Card(
    dbc.CardBody([
        html.H4("VM Configuration"),
        dbc.Row([
            dbc.Col(dbc.Input(id="cpu", type="number", placeholder="CPU %", value=45)),
            dbc.Col(dbc.Input(id="memory", type="number", placeholder="Memory (MB)", value=8192))
        ], className="mb-2"),
        dbc.Row([
            dbc.Col(dbc.Input(id="cores", type="number", placeholder="Cores", value=4)),
            dbc.Col(dbc.Input(id="hour", type="number", placeholder="Hour", value=14))
        ], className="mb-2"),
        dbc.Button("Predict Scaling", id="predict-btn", color="primary"),
        html.Hr(),
        html.H5(id="prediction-result", className="text-success")
    ])
)

# ================= ANALYTICS =================
def analytics_layout():
    cpu_fig = go.Figure(
        data=[go.Histogram(x=df["avg_cpu"], nbinsx=30)],
        layout=go.Layout(title="CPU Usage Distribution")
    )

    scale_counts = df["scaling_action"].value_counts()
    scale_fig = go.Figure(
        data=[go.Pie(labels=scale_counts.index, values=scale_counts.values)],
        layout=go.Layout(title="Scaling Actions Distribution")
    )

    return dbc.Row([
        dbc.Col(dcc.Graph(figure=cpu_fig), md=6),
        dbc.Col(dcc.Graph(figure=scale_fig), md=6)
    ])

# ================= PERFORMANCE =================
def performance_layout():
    table = dash_table.DataTable(
        columns=[{"name": i, "id": i} for i in df.columns],
        data=df.head(10).to_dict("records"),
        style_table={"overflowX": "auto"}
    )
    return dbc.Card(dbc.CardBody([html.H4("Dataset Preview"), table]))

# ================= TAB CONTENT =================
@app.callback(
    Output("tab-content", "children"),
    Input("tabs", "active_tab")
)
def render_tab(tab):
    if tab == "predict":
        return prediction_card
    elif tab == "analytics":
        return analytics_layout()
    elif tab == "performance":
        return performance_layout()

# ================= PREDICTION CALLBACK =================
@app.callback(
    Output("prediction-result", "children"),
    Input("predict-btn", "n_clicks"),
    State("cpu", "value"),
    State("memory", "value"),
    State("cores", "value"),
    State("hour", "value")
)
def predict(n, cpu, mem, cores, hour):
    if not n:
        return ""

    input_df = pd.DataFrame([{
        "avg_cpu": cpu,
        "memory_mb": mem,
        "core_count": cores,
        "hour": hour,
        "day_of_week": 1
    }])[features]

    pred = model.predict(input_df)[0]
    label = label_encoder.inverse_transform([pred])[0]

    return f"Recommended Action: {label.upper()}"

# ================= LAYOUT =================
app.layout = dbc.Container([
    header,
    tabs,
    html.Div(id="tab-content", className="mt-3")
], fluid=True)

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
