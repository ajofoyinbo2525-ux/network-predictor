import streamlit as st 
import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree
import folium
from streamlit_folium import st_folium

EARTH_RADIUS_KM = 6371

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Nigeria Mobile Network Predictor",
    layout="wide"
)

st.title("📡 Nigeria Mobile Network Predictor")
st.write(
    "Click anywhere on the map or enter coordinates to find the "
    "**nearest known mobile network infrastructure** in Nigeria."
)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv(
        "Nigeria_2G_3G_4G_All_Operators_ArcGIS.csv"
    )

df = load_data()

coords = np.radians(df[['Latitude', 'Longitude']])
tree = BallTree(coords, metric='haversine')

# ---------------- CONFIDENCE FUNCTION ----------------
def confidence_label(distance_km):
    if distance_km <= 2:
        return "Very High"
    elif distance_km <= 5:
        return "High"
    elif distance_km <= 15:
        return "Medium"
    else:
        return "Low (Nearest Infrastructure Only)"

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("Input Location")

lat = st.sidebar.number_input(
    "Latitude", value=9.0820, format="%.6f"
)
lon = st.sidebar.number_input(
    "Longitude", value=8.6753, format="%.6f"
)

k = st.sidebar.slider(
    "Nearby sites to analyze", 3, 20, 10
)

# ---------------- MAP ----------------
m = folium.Map(location=[lat, lon], zoom_start=6)

folium.Marker(
    [lat, lon],
    popup="Selected Location",
    icon=folium.Icon(color="blue")
).add_to(m)

map_data = st_folium(m, height=500, width=900)

if map_data and map_data["last_clicked"]:
    lat = map_data["last_clicked"]["lat"]
    lon = map_data["last_clicked"]["lng"]

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Network"):

    point = np.radians([[lat, lon]])
    dist, idx = tree.query(point, k=k)

    nearby = df.iloc[idx[0]]
    distances_km = dist[0] * EARTH_RADIUS_KM
    nearest_km = distances_km[0]

    # Majority vote
    operator = nearby["Network_Operator"].mode()[0]
    generation = nearby["Network_Generation"].mode()[0]

    # Probability scoring
    operator_prob = (
        nearby["Network_Operator"]
        .value_counts(normalize=True) * 100
    )

    confidence = confidence_label(nearest_km)

    st.success("Prediction Complete")

    col1, col2, col3 = st.columns(3)
    col1.metric("📶 Nearest Operator", operator)
    col2.metric("📡 Network Generation", generation)
    col3.metric("📍 Distance (km)", f"{nearest_km:.2f}")

    st.metric("📊 Confidence Level", confidence)

    st.subheader("Operator Probability (%)")
    st.dataframe(
        operator_prob.reset_index()
        .rename(columns={
            "index": "Operator",
            "Network_Operator": "Probability (%)"
        })
    )

    st.subheader("Nearest Network Sites")
    nearby_display = nearby.copy()
    nearby_display["Distance_km"] = distances_km
    st.dataframe(
        nearby_display[[
            "Network_Operator",
            "Network_Generation",
            "Latitude",
            "Longitude",
            "Distance_km"
        ]].head(10),
        use_container_width=True
    )

    st.caption(
        "⚠️ Results represent nearest known network infrastructure, "
        "not guaranteed coverage or signal strength."
    )
