from __future__ import annotations

import json
import os
import pickle
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

# OpenWeather API key for the Weather page
OPENWEATHER_API_KEY = os.getenv(
    "OPENWEATHER_API_KEY",
    "ca0d2210fad811619040b5195203d882",
)


def get_current_weather(city: str):
    """Fetch current weather for a city from OpenWeather."""
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={
            "q": city,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric",
        },
        timeout=10,
    )
    if response.status_code == 401:
        raise RuntimeError(
            "Weather API key is not active yet. New OpenWeather keys can take some time to activate."
        )
    if response.status_code == 404:
        raise RuntimeError("City not found. Please enter a valid city name.")
    response.raise_for_status()
    return response.json()




def find_file(*candidates: str) -> Path | None:
    """Return the first existing file among several possible filenames."""
    for name in candidates:
        path = BASE_DIR / name
        if path.exists():
            return path
    return None


DATA_PATH = find_file("crop_yield_dataset.csv")
CHATBOT_PATH = find_file(
    "crop_yield_responses.json",
    "1784917544070_crop_yield_responses.json",
    "1784877113422_crop_yield_responses.json",
)

# ---------------------------------------------------------------------------
# Static reference images (royalty-free, Unsplash License — free to use)
# ---------------------------------------------------------------------------
HERO_IMAGE = "https://images.unsplash.com/photo-1717735418396-b972808504ff?fm=jpg&q=80&w=1600&auto=format&fit=crop"
GALLERY_IMAGES = [
    ("https://images.unsplash.com/photo-1607460694867-af0c6d6f2c52?fm=jpg&q=80&w=800&auto=format&fit=crop", "Wheat"),
    ("https://images.unsplash.com/photo-1745237511288-353dd386e65e?fm=jpg&q=80&w=800&auto=format&fit=crop", "Rice"),
    ("https://images.unsplash.com/photo-1723645013435-c3c8948faf59?fm=jpg&q=80&w=800&auto=format&fit=crop", "Maize"),
]

# ---------------------------------------------------------------------------
# Feature schemas
# ---------------------------------------------------------------------------
# The ANN was trained on 12 columns (numeric + factorized categoricals).
ANN_NUMERIC_FEATURES = [
    "Soil_pH", "Rainfall_mm", "Temperature_C", "Humidity_pct",
    "Fertilizer_Used_kg", "Pesticides_Used_kg", "Planting_Density",
]
ANN_CATEGORICAL_FEATURES = ["Crop", "Region", "Soil_Type", "Irrigation", "Previous_Crop"]
ANN_FEATURE_ORDER = [
    "Crop", "Region", "Soil_Type", "Soil_pH", "Rainfall_mm", "Temperature_C",
    "Humidity_pct", "Fertilizer_Used_kg", "Irrigation", "Pesticides_Used_kg",
    "Planting_Density", "Previous_Crop",
]

# The classical ML models were trained on these 6 numeric columns only.
RF_FEATURES = [
    "Rainfall_mm", "Temperature_C", "Humidity_pct",
    "Fertilizer_Used_kg", "Pesticides_Used_kg", "Planting_Density",
]

# Exact pd.factorize() order recovered from the real crop_yield_dataset.csv —
# index position IS the training-time integer code. Do not reorder.
CATEGORY_OPTIONS = {
    "Crop": ["Maize", "Barley", "Rice", "Wheat"],
    "Region": ["Region_C", "Region_D", "Region_B", "Region_A"],
    "Soil_Type": ["Sandy", "Loam", "Clay"],
    "Irrigation": ["Drip", "Sprinkler", "Flood"],
    "Previous_Crop": ["Rice", "Barley", "Wheat", "Maize"],
}

FEATURE_LABELS = {
    "Rainfall_mm": "🌧️ Rainfall (mm)",
    "Temperature_C": "🌡️ Temperature (°C)",
    "Humidity_pct": "💧 Humidity (%)",
    "Fertilizer_Used_kg": "🧪 Fertilizer Used (kg)",
    "Pesticides_Used_kg": "🐛 Pesticides Used (kg)",
    "Planting_Density": "🌱 Planting Density (plants/m²)",
    "Soil_pH": "⚗️ Soil pH",
    "Crop": "🌾 Crop",
    "Region": "📍 Region",
    "Soil_Type": "🪨 Soil Type",
    "Irrigation": "🚿 Irrigation Method",
    "Previous_Crop": "↩️ Previous Crop",
}

DEFAULTS = {
    "Rainfall_mm": 850.0,
    "Temperature_C": 26.0,
    "Humidity_pct": 65.0,
    "Fertilizer_Used_kg": 150.0,
    "Pesticides_Used_kg": 18.0,
    "Planting_Density": 110.0,
    "Soil_pH": 6.5,
}

CLASS_ORDER = ["Low", "Medium", "High"]
CLASS_COLORS = {"Low": "#e07a3f", "Medium": "#3f78b0", "High": "#1c8a4b"}

# ---------------------------------------------------------------------------
# Page config + theme
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AgriVision AI", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Poppins', sans-serif; }

    .stApp {
        background: linear-gradient(180deg, #f6fbf3 0%, #fdfaf0 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(200deg, #0b3d24, #157a45 65%, #2fa864);
    }
    [data-testid="stSidebar"] * { color: #f4fff0 !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.25); }

    .hero {
        position: relative;
        border-radius: 26px;
        overflow: hidden;
        padding: 56px 44px;
        color: white;
        margin-bottom: 26px;
        background-size: cover;
        background-position: center;
        box-shadow: 0 18px 40px rgba(15, 70, 35, 0.25);
    }
    .hero::before {
        content: "";
        position: absolute; inset: 0;
        background: linear-gradient(120deg, rgba(6,44,22,0.88), rgba(20,110,60,0.55));
    }
    .hero-content { position: relative; z-index: 1; max-width: 720px; }
    .hero-content h1 { font-size: 2.4rem; margin-bottom: 10px; }
    .hero-content p { font-size: 1.05rem; opacity: 0.95; line-height: 1.55; }
    .hero-badge {
        display: inline-block; background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.4); border-radius: 999px;
        padding: 5px 16px; font-size: 0.82rem; margin-bottom: 16px; letter-spacing: 0.03em;
    }

    .card {
        padding: 22px; border-radius: 18px; background: white;
        border: 1px solid #e3f0e4; box-shadow: 0 8px 22px rgba(20, 100, 55, 0.08);
        height: 100%;
    }
    .result-high { border-left: 6px solid #1c8a4b; }
    .result-medium { border-left: 6px solid #3f78b0; }
    .result-low { border-left: 6px solid #e07a3f; }

    .gallery-caption {
        text-align: center; font-weight: 600; color: #0b3d24;
        margin-top: 6px; font-family: 'Poppins', sans-serif;
    }
    .pill {
        display: inline-block; padding: 3px 12px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; color: white; margin-right: 6px;
    }
    section[data-testid="stSidebar"] .stRadio label { font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Robust ANN loader — rebuilds the architecture and loads raw weights if the
# saved .keras file was produced by a different Keras/TensorFlow version.
# ---------------------------------------------------------------------------
def load_ann_model(path: Path):
    from tensorflow.keras.models import load_model

    try:
        return load_model(path)
    except Exception:
        pass

    # Fallback: rebuild the known architecture and load raw weights from the
    # .keras zip archive (config.json / model.weights.h5).
    import zipfile
    import tempfile
    import h5py
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Input

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(path, "r") as archive:
            archive.extractall(tmp)
        weights_path = Path(tmp) / "model.weights.h5"
        with h5py.File(weights_path, "r") as f:
            layer_names = [key.split("\\")[-1] for key in f.keys() if key.startswith("layers")]
            layer_shapes = {}
            for name in layer_names:
                grp = f["layers\\" + name]["vars"]
                layer_shapes[name] = (np.array(grp["0"]), np.array(grp["1"]))

        ordered = sorted(layer_shapes.keys(), key=lambda n: (len(n), n))
        input_dim = layer_shapes[ordered[0]][0].shape[0]

        model = Sequential([Input(shape=(input_dim,))])
        for name in ordered:
            kernel, bias = layer_shapes[name]
            units = kernel.shape[1]
            activation = "softmax" if name == ordered[-1] else "relu"
            model.add(Dense(units, activation=activation, name=name))
        model.build((None, input_dim))
        for name in ordered:
            kernel, bias = layer_shapes[name]
            model.get_layer(name).set_weights([kernel, bias])

        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model


@st.cache_resource
def load_assets():
    assets = {"ml_models": {}, "rf_scaler": None, "ann_model": None, "ann_scaler": None, "metrics": {}}

    # Prefer the full dict of classical models (models.pkl); fall back to a
    # single saved model (model.pkl / model1.pkl) under a generic name.
    models_path = find_file("models.pkl")
    single_model_path = find_file("model.pkl", "model1.pkl")
    if models_path:
        with open(models_path, "rb") as file:
            loaded = pickle.load(file)
        assets["ml_models"] = loaded if isinstance(loaded, dict) else {"Saved Model": loaded}
    elif single_model_path:
        with open(single_model_path, "rb") as file:
            assets["ml_models"] = {"Random Forest": pickle.load(file)}

    rf_scaler_path = find_file("rf_scaler.pkl", "scaler1.pkl")
    if rf_scaler_path:
        with open(rf_scaler_path, "rb") as file:
            assets["rf_scaler"] = pickle.load(file)

    ann_scaler_path = find_file("scaler.pkl")
    if ann_scaler_path:
        with open(ann_scaler_path, "rb") as file:
            assets["ann_scaler"] = pickle.load(file)

    ann_path = find_file("ann_model.keras", "model.keras")
    if ann_path:
        assets["ann_model"] = load_ann_model(ann_path)

    metrics = {}
    accuracy_file = find_file("model_accuracies.json")
    if accuracy_file:
        with open(accuracy_file, encoding="utf-8") as file:
            raw = json.load(file)
        for key, value in raw.items():
            if isinstance(value, (int, float)):
                metrics[key] = float(value) / 100 if float(value) > 1 else float(value)

    ann_results_file = find_file("ann_results.json")
    if ann_results_file:
        with open(ann_results_file, encoding="utf-8") as file:
            raw = json.load(file)
        for key, value in raw.items():
            if "accuracy" in key.lower() and isinstance(value, (int, float)):
                metrics["ANN (Deep Learning)"] = float(value) / 100 if float(value) > 1 else float(value)

    assets["metrics"] = metrics
    return assets


@st.cache_data
def load_dataset():
    if DATA_PATH and DATA_PATH.exists():
        return pd.read_csv(DATA_PATH), False
    return None, True


@st.cache_data
def load_chatbot():
    if not CHATBOT_PATH:
        return {}
    with open(CHATBOT_PATH, encoding="utf-8") as file:
        return json.load(file)


try:
    assets = load_assets()
except Exception as error:
    st.error(f"Could not load model assets: {error}")
    st.stop()

df, is_demo_data = load_dataset()
knowledge_base = load_chatbot()


def chatbot_response(user_text: str) -> str:
    cleaned = user_text.lower().strip()
    for intent, content in knowledge_base.items():
        if intent in {"encouragements", "fallback"}:
            continue
        for pattern in content.get("patterns", []):
            if re.search(r"\b" + re.escape(pattern.lower()) + r"\b", cleaned):
                return random.choice(content.get("responses", ["I can help with agriculture."]))
    fallback = knowledge_base.get("fallback", {}).get(
        "responses", ["Please ask a question related to farming or crop yield."]
    )
    return random.choice(fallback)


def predict_ann(inputs: dict):
    model = assets["ann_model"]
    scaler = assets["ann_scaler"]
    if model is None:
        raise RuntimeError("ANN model is unavailable.")

    row = {}
    for col in ANN_FEATURE_ORDER:
        if col in ANN_CATEGORICAL_FEATURES:
            row[col] = CATEGORY_OPTIONS[col].index(inputs[col])
        else:
            row[col] = inputs[col]
    frame = pd.DataFrame([row], columns=ANN_FEATURE_ORDER)

    scaled = scaler.transform(frame) if scaler is not None else frame.values
    probabilities = np.asarray(model.predict(scaled, verbose=0)).reshape(-1)
    predicted_index = int(np.argmax(probabilities))
    return CLASS_ORDER[predicted_index], probabilities


def predict_ml(model_name: str, inputs: dict):
    model = assets["ml_models"][model_name]
    scaler = assets["rf_scaler"]
    if model is None:
        raise RuntimeError(f"{model_name} is unavailable.")

    frame = pd.DataFrame([[inputs[col] for col in RF_FEATURES]], columns=RF_FEATURES)
    scaled = scaler.transform(frame) if scaler is not None else frame.values
    prediction = model.predict(scaled)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        proba_raw = model.predict_proba(scaled)[0]
        classes = list(model.classes_)
        probabilities = np.array([proba_raw[classes.index(c)] if c in classes else 0.0 for c in CLASS_ORDER])
    return str(prediction), probabilities


def probability_chart(probabilities, title):
    figure = go.Figure(
        go.Bar(
            x=CLASS_ORDER,
            y=probabilities,
            marker_color=[CLASS_COLORS[c] for c in CLASS_ORDER],
            text=[f"{p:.1%}" for p in probabilities],
            textposition="outside",
        )
    )
    figure.update_layout(
        title=title, yaxis_range=[0, 1.08], yaxis_title="Probability",
        margin=dict(t=50, b=10, l=10, r=10), height=320,
    )
    return figure


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌾 AgriVision AI")
    st.caption("Smart Agriculture Intelligence Platform")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        [
            "🏠 Home",
            "🔮 Yield Classification",
            "📊 Model Comparison",
            "📈 Data Analytics",
            "🌦️ Weather",
            "🤖 Chatbot",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Models loaded")
    st.write("✅ ANN (Deep Learning)" if assets["ann_model"] is not None else "⚠️ ANN unavailable")
    st.write(f"✅ {len(assets['ml_models'])} classical ML models" if assets["ml_models"] else "⚠️ No classical models")
    st.caption(f"Chatbot intents: {len(knowledge_base)}")

# ---------------------------------------------------------------------------
# HOME
# ---------------------------------------------------------------------------
if page == "🏠 Home":
    st.markdown(
        f"""
        <div class="hero" style="background-image: url('{HERO_IMAGE}');">
            <div class="hero-content">
                <div class="hero-badge">AI-POWERED · AGRICULTURE · CROP YIELD</div>
                <h1>Grow Smarter with AgriVision AI</h1>
                <p>
                    Predict crop-yield categories with a deep-learning ANN, compare six classical
                    machine-learning models, explore rainfall &amp; soil analytics, and chat with an
                    agriculture assistant — all in one place.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = st.columns(4)
    metric_style = [
        ("Dataset Rows", f"{len(df):,}" if df is not None else "N/A"),
        ("Input Features (ANN)", len(ANN_FEATURE_ORDER)),
        ("ML Models Available", len(assets["ml_models"]) + int(assets["ann_model"] is not None)),
        ("Chatbot Topics", len(knowledge_base)),
    ]
    for col, (label, value) in zip(columns, metric_style):
        col.markdown(f'<div class="card"><h3 style="margin:0;color:#157a45">{value}</h3>'
                      f'<p style="margin:0;color:#555">{label}</p></div>', unsafe_allow_html=True)

    st.markdown("###   ")
    st.subheader("🌍 Crops in Focus")
    gallery_cols = st.columns(3)
    for col, (url, name) in zip(gallery_cols, GALLERY_IMAGES):
        with col:
            st.image(url, use_container_width=True)
            st.markdown(f'<div class="gallery-caption">{name}</div>', unsafe_allow_html=True)

    st.markdown("###   ")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="card">
            <h4>🧠 How it works</h4>
            <ol>
              <li>Enter soil, weather and farm-management conditions.</li>
              <li>The ANN (5-layer neural network) scores Low / Medium / High yield.</li>
              <li>Compare against a Random Forest baseline for a sanity check.</li>
              <li>Explore historical patterns on the Data Analytics page.</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        best_model = max(assets["metrics"], key=assets["metrics"].get) if assets["metrics"] else None
        st.markdown(
            f"""
            <div class="card">
            <h4>🏆 Best performing model</h4>
            <p style="font-size:1.6rem;color:#157a45;margin:6px 0;"><b>{best_model or "N/A"}</b></p>
            <p style="color:#555">
                {f"{assets['metrics'][best_model]:.2%} test accuracy" if best_model else "Run the Model Comparison page for details."}
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------------------------
elif page == "🔮 Yield Classification":
    st.title("🔮 Crop Yield Category Classification")
    st.caption("Primary model: 5-layer Artificial Neural Network · 12 input features")

    with st.form("ann_form"):
        st.markdown("#### Farm & Field Conditions")
        c1, c2, c3 = st.columns(3)
        with c1:
            crop = st.selectbox(FEATURE_LABELS["Crop"], CATEGORY_OPTIONS["Crop"])
            region = st.selectbox(FEATURE_LABELS["Region"], CATEGORY_OPTIONS["Region"])
            soil_type = st.selectbox(FEATURE_LABELS["Soil_Type"], CATEGORY_OPTIONS["Soil_Type"])
            irrigation = st.selectbox(FEATURE_LABELS["Irrigation"], CATEGORY_OPTIONS["Irrigation"])
        with c2:
            previous_crop = st.selectbox(FEATURE_LABELS["Previous_Crop"], CATEGORY_OPTIONS["Previous_Crop"])
            soil_ph = st.number_input(FEATURE_LABELS["Soil_pH"], 3.5, 9.5, DEFAULTS["Soil_pH"], step=0.1)
            rainfall = st.number_input(FEATURE_LABELS["Rainfall_mm"], 0.0, 3000.0, DEFAULTS["Rainfall_mm"])
            temperature = st.number_input(FEATURE_LABELS["Temperature_C"], -5.0, 55.0, DEFAULTS["Temperature_C"])
        with c3:
            humidity = st.number_input(FEATURE_LABELS["Humidity_pct"], 0.0, 100.0, DEFAULTS["Humidity_pct"])
            fertilizer = st.number_input(FEATURE_LABELS["Fertilizer_Used_kg"], 0.0, 1000.0, DEFAULTS["Fertilizer_Used_kg"])
            pesticides = st.number_input(FEATURE_LABELS["Pesticides_Used_kg"], 0.0, 200.0, DEFAULTS["Pesticides_Used_kg"])
            planting_density = st.number_input(FEATURE_LABELS["Planting_Density"], 0.0, 500.0, DEFAULTS["Planting_Density"])

        submitted = st.form_submit_button("🌱 Predict Yield Category", use_container_width=True)

    st.caption(
        "ℹ️ Crop / Region / Soil / Irrigation / Previous-crop are encoded using the exact category order "
        "recovered from your training dataset (`pd.factorize`), so predictions line up with how the models were trained."
    )

    if submitted:
        if assets["ann_model"] is None or assets["ann_scaler"] is None:
            st.error("ANN model or scaler is missing — cannot predict.")
        else:
            inputs = {
                "Crop": crop, "Region": region, "Soil_Type": soil_type, "Irrigation": irrigation,
                "Previous_Crop": previous_crop, "Soil_pH": soil_ph, "Rainfall_mm": rainfall,
                "Temperature_C": temperature, "Humidity_pct": humidity, "Fertilizer_Used_kg": fertilizer,
                "Pesticides_Used_kg": pesticides, "Planting_Density": planting_density,
            }
            try:
                classification_class, probabilities = predict_ann(inputs)
                css_class = f"result-{classification_class.lower()}"
                st.markdown(
                    f"""
                    <div class="card {css_class}">
                        <span class="pill" style="background:{CLASS_COLORS[classification_class]}">
                            Classification: {classification_class.upper()} YIELD
                        </span>
                        <p style="margin-top:10px;color:#555;">
                            Confidence: <b>{np.max(probabilities):.1%}</b>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(probability_chart(probabilities, "ANN class probabilities"), use_container_width=True)
            except Exception as error:
                st.error(f"Classification failed: {error}")

            with st.expander("🌲 Compare with classical ML models (numeric features only)"):
                st.caption(
                    "These 6 models were trained on Rainfall, Temperature, Humidity, Fertilizer, "
                    "Pesticides and Planting Density only — they don't see soil/crop/region."
                )
                if not assets["ml_models"]:
                    st.info("No classical ML models available.")
                else:
                    chosen = st.multiselect(
                        "Select model(s)", list(assets["ml_models"].keys()),
                        default=[max(assets["metrics"], key=assets["metrics"].get)] if assets["metrics"] else [],
                        key="ml_model_choice",
                    )
                    ml_inputs = {
                        "Rainfall_mm": rainfall, "Temperature_C": temperature, "Humidity_pct": humidity,
                        "Fertilizer_Used_kg": fertilizer, "Pesticides_Used_kg": pesticides,
                        "Planting_Density": planting_density,
                    }
                    rows = []
                    for model_name in chosen:
                        try:
                            ml_class, ml_probabilities = predict_ml(model_name, ml_inputs)
                            rows.append({
                                "Model": model_name,
                                "Classification": ml_class,
                                "Accuracy": assets["metrics"].get(model_name),
                                "Confidence": float(np.max(ml_probabilities)) if ml_probabilities is not None else None,
                            })
                        except Exception as error:
                            st.error(f"{model_name} prediction failed: {error}")
                    if rows:
                        result_df = pd.DataFrame(rows)
                        result_df["Accuracy"] = result_df["Accuracy"].map(lambda v: f"{v:.2%}" if v is not None else "N/A")
                        result_df["Confidence"] = result_df["Confidence"].map(lambda v: f"{v:.2%}" if v is not None else "N/A")
                        st.dataframe(result_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------------------------
elif page == "📊 Model Comparison":
    st.title("📊 Model Accuracy Comparison")
    st.caption("Test-set accuracy captured during training (see model_accuracies.json / ann_results.json)")

    metrics = assets["metrics"]
    if not metrics:
        st.warning("No accuracy metrics found.")
    else:
        comparison = pd.DataFrame(
            [{"Model": name, "Accuracy": value * 100,
              "Type": "Deep Learning" if "ANN" in name else "Machine Learning"}
             for name, value in metrics.items()]
        ).sort_values("Accuracy", ascending=False)

        st.dataframe(comparison, use_container_width=True, hide_index=True)

        figure = px.bar(
            comparison, x="Model", y="Accuracy", color="Type",
            text=comparison["Accuracy"].map(lambda v: f"{v:.2f}%"),
            title="All Models — Test Accuracy",
            color_discrete_map={"Deep Learning": "#1c8a4b", "Machine Learning": "#3f78b0"},
        )
        figure.update_traces(textposition="outside")
        figure.update_layout(yaxis_range=[0, 105])
        st.plotly_chart(figure, use_container_width=True)

        if "Logistic Regression" in metrics and "ANN (Deep Learning)" in metrics:
            st.subheader("Logistic Regression vs ANN")
            lr_ann = comparison[comparison["Model"].isin(["Logistic Regression", "ANN (Deep Learning)"])]
            fig2 = px.bar(
                lr_ann, x="Model", y="Accuracy", text=lr_ann["Accuracy"].map(lambda v: f"{v:.2f}%"),
                title="Classical ML vs Deep Learning", color="Model",
                color_discrete_map={"Logistic Regression": "#3f78b0", "ANN (Deep Learning)": "#1c8a4b"},
            )
            fig2.update_traces(textposition="outside")
            fig2.update_layout(yaxis_range=[0, 105], showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------------
# DATA ANALYTICS
# ---------------------------------------------------------------------------
elif page == "📈 Data Analytics":
    st.title("📈 Dataset Analytics")

    if df is None:
        st.warning("No dataset available. Place a `crop_yield_dataset.csv` next to app.py.")
        st.stop()

    if is_demo_data:
        st.info(
            "Showing a **synthetic demo dataset** (patterns only, not real data) so every chart below "
            "renders out of the box. Replace `crop_yield_dataset.csv` with your real data to see live analytics."
        )

    if "Yield_Category" not in df.columns and "Yield_ton_per_ha" in df.columns:
        df["Yield_Category"] = pd.qcut(df["Yield_ton_per_ha"], q=3, labels=CLASS_ORDER)

    st.dataframe(df.head(20), use_container_width=True)

    if "Yield_ton_per_ha" in df.columns:
        cols = st.columns(3)
        cols[0].metric("Average Yield", f"{df['Yield_ton_per_ha'].mean():.2f} t/ha")
        cols[1].metric("Maximum Yield", f"{df['Yield_ton_per_ha'].max():.2f} t/ha")
        cols[2].metric("Minimum Yield", f"{df['Yield_ton_per_ha'].min():.2f} t/ha")

        st.plotly_chart(
            px.histogram(df, x="Yield_ton_per_ha", nbins=35, title="Yield Distribution",
                          color_discrete_sequence=["#1c8a4b"]),
            use_container_width=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.scatter(df, x="Rainfall_mm", y="Yield_ton_per_ha",
                           color="Yield_Category" if "Yield_Category" in df.columns else None,
                           category_orders={"Yield_Category": CLASS_ORDER},
                           color_discrete_map=CLASS_COLORS, title="Rainfall vs Yield",
                           trendline="ols" if df.shape[0] < 5000 else None),
                use_container_width=True,
            )
        with c2:
            if "Yield_Category" in df.columns:
                st.plotly_chart(
                    px.box(df, x="Yield_Category", y="Temperature_C", category_orders={"Yield_Category": CLASS_ORDER},
                           color="Yield_Category", color_discrete_map=CLASS_COLORS,
                           title="Temperature by Yield Category"),
                    use_container_width=True,
                )

        c3, c4 = st.columns(2)
        if "Yield_Category" in df.columns:
            with c3:
                st.plotly_chart(
                    px.box(df, x="Yield_Category", y="Fertilizer_Used_kg", category_orders={"Yield_Category": CLASS_ORDER},
                           color="Yield_Category", color_discrete_map=CLASS_COLORS,
                           title="Fertilizer Use by Yield Category"),
                    use_container_width=True,
                )
            with c4:
                st.plotly_chart(
                    px.box(df, x="Yield_Category", y="Planting_Density", category_orders={"Yield_Category": CLASS_ORDER},
                           color="Yield_Category", color_discrete_map=CLASS_COLORS,
                           title="Planting Density by Yield Category"),
                    use_container_width=True,
                )

    if "Crop" in df.columns:
        st.plotly_chart(
            px.pie(df, names="Crop", title="Crop Distribution", hole=0.45,
                   color_discrete_sequence=px.colors.sequential.Greens_r),
            use_container_width=True,
        )

    numeric = df.select_dtypes(include=np.number)
    if len(numeric.columns) >= 2:
        st.plotly_chart(
            px.imshow(numeric.corr(), text_auto=".2f", aspect="auto",
                      title="Correlation Matrix", color_continuous_scale="Greens"),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# WEATHER
# ---------------------------------------------------------------------------
elif page == "🌦️ Weather":
    st.title("🌦️ Live Weather")
    st.caption("Check current weather conditions for any city using OpenWeather.")

    city = st.text_input("🏙️ Enter city name", value="Delhi")

    if st.button("🔍 Get Weather", use_container_width=True):
        if not city.strip():
            st.warning("Please enter a city name.")
        else:
            try:
                weather_data = get_current_weather(city.strip())

                location_name = weather_data.get("name", city.title())
                country = weather_data.get("sys", {}).get("country", "")
                weather_main = weather_data.get("weather", [{}])[0]
                description = weather_main.get("description", "N/A").title()
                icon_code = weather_main.get("icon")
                main = weather_data.get("main", {})
                wind = weather_data.get("wind", {})

                st.subheader(f"📍 {location_name}{', ' + country if country else ''}")

                if icon_code:
                    st.image(
                        f"https://openweathermap.org/img/wn/{icon_code}@2x.png",
                        width=90,
                    )
                st.markdown(f"### {description}")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("🌡️ Temperature", f"{main.get('temp', 0):.1f} °C")
                c2.metric("🤗 Feels Like", f"{main.get('feels_like', 0):.1f} °C")
                c3.metric("💧 Humidity", f"{main.get('humidity', 0)}%")
                c4.metric("💨 Wind Speed", f"{wind.get('speed', 0):.1f} m/s")

                c5, c6 = st.columns(2)
                c5.metric("🔽 Minimum Temp", f"{main.get('temp_min', 0):.1f} °C")
                c6.metric("🔼 Maximum Temp", f"{main.get('temp_max', 0):.1f} °C")

            except requests.RequestException as error:
                st.error(f"Could not fetch weather data: {error}")
            except Exception as error:
                st.error(str(error))


elif page == "🤖 Chatbot":
    st.title("🤖 AgriVision Agriculture Chatbot")
    st.caption(f"Trained on {len(knowledge_base)} agriculture topics — soil, weather, crops, models & more.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! Ask me about crops, rainfall, soil, weather or yield prediction."}
        ]

    suggestions = ["What affects crop yield?", "How does rainfall affect crops?", "Tell me about soil pH", "What is Random Forest?"]
    st.write("Try asking:")
    sug_cols = st.columns(len(suggestions))
    clicked = None
    for col, text in zip(sug_cols, suggestions):
        if col.button(text, use_container_width=True):
            clicked = text

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_message = st.chat_input("Ask an agriculture question") or clicked

    if user_message:
        st.session_state.messages.append({"role": "user", "content": user_message})
        response = chatbot_response(user_message)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()