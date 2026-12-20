import time
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# Configuration
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "traffic_data.csv"

MIN_DURATION = 0.5
REFRESH_INTERVAL = 0.25

COLORS = {
    "Low": "green",
    "Moderate": "orange",
    "High": "red",
    "Pending": "blue",
    "Unknown": "gray"
}

CAMERAS = [
    {
        "id": "CAM-01",
        "name": "Traffic Camera 01",
        "location": "Kutahya City Center",
        "latitude": 39.4192,
        "longitude": 29.9857,
        "data_file": DATA_FILE,
        "radius": 250
    },
    {
        "id": "CAM-02",
        "name": "Traffic Camera 02",
        "location": "Northern Traffic Zone",
        "latitude": 39.4350,
        "longitude": 29.9770,
        "data_file": None,
        "radius": 300
    },
    {
        "id": "CAM-03",
        "name": "Traffic Camera 03",
        "location": "Eastern Traffic Zone",
        "latitude": 39.4200,
        "longitude": 30.0150,
        "data_file": None,
        "radius": 200
    }
]

# Page configuration
st.set_page_config(
    page_title="Smart Traffic Intelligence",
    layout="wide"
)

# Interface styling
st.markdown("""
<style>
.block-container {
    max-width: 1440px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

[data-testid="stMetricValue"] {
    font-size: 1.65rem;
}

[data-testid="stMetricLabel"] {
    font-size: 0.9rem;
}

[data-baseweb="tab-list"] {
    gap: 1.5rem;
}

[data-baseweb="tab"] {
    font-size: 0.95rem;
    padding: 0.6rem 0;
}
</style>
""", unsafe_allow_html=True)

# Load traffic data
required_columns = {
    "Time",
    "Total Vehicles",
    "Moving Away",
    "Moving Toward",
    "Cars",
    "Trucks",
    "Buses",
    "Motorcycles",
    "Traffic Flow",
    "Current Vehicles",
    "Average Vehicles",
    "Peak Vehicles",
    "Average Speed",
    "Congestion Level"
}

try:
    df = pd.read_csv(DATA_FILE)

except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
    st.error(f"Cannot read traffic_data.csv: {exc}")
    st.stop()

missing = required_columns - set(df.columns)

if missing:
    st.error("Missing columns: " + ", ".join(sorted(missing)))
    st.stop()

df["Time"] = pd.to_numeric(
    df["Time"],
    errors="coerce"
)

df = (
    df.dropna(subset=["Time"])
    .sort_values("Time")
    .reset_index(drop=True)
)

if df.empty:
    st.error("Traffic dataset is empty.")
    st.stop()

final_data = df.iloc[-1]

min_time = float(df["Time"].iloc[0])
max_time = float(df["Time"].iloc[-1])


# Data helper functions
def speed_label(row):
    value = row.get("Average Speed")

    return (
        f"{value:.2f} px/s"
        if pd.notna(value)
        else "N/A"
    )


def score_label(row):
    value = row.get("Congestion Score")

    return (
        f"{value:.1f}/100"
        if pd.notna(value)
        else "N/A"
    )


def group_states(data):
    states = data["Congestion Level"].fillna("Unknown")

    return states.ne(states.shift()).cumsum()


def traffic_state(data):

    row = data.iloc[-1]

    raw = row["Congestion Level"]

    if pd.isna(raw) or raw not in (
        "Low",
        "Moderate",
        "High",
        "Unknown"
    ):
        raw = "Unknown"

    groups = group_states(data)

    latest = data.loc[groups == groups.iloc[-1]]

    duration = round(
        float(
            latest["Time"].iloc[-1]
            - latest["Time"].iloc[0]
        ),
        3
    )

    level = (
        "Pending"
        if raw in ("Moderate", "High")
        and duration < MIN_DURATION
        else raw
    )

    return row, level, duration


# Traffic alert history
def build_alert_history(data):

    alerts = []

    for _, group in data.groupby(group_states(data)):

        level = group["Congestion Level"].iloc[0]

        start = float(group["Time"].iloc[0])
        end = float(group["Time"].iloc[-1])

        duration = round(end - start, 3)

        if (
            level not in ("Moderate", "High")
            or duration < MIN_DURATION
        ):
            continue

        alerts.append({
            "Camera ID": "CAM-01",
            "Start Time (s)": round(start, 3),
            "End Time (s)": round(end, 3),
            "Duration (s)": duration,
            "Congestion Level": level,
            "Average Vehicles": round(
                group["Current Vehicles"].mean(), 2
            ),
            "Average Speed (px/s)": round(
                group["Average Speed"].mean(), 2
            ),
            "Average Flow (veh/min)": round(
                group["Traffic Flow"].mean(), 2
            )
        })

    return pd.DataFrame(alerts)


def show_alert_history(data, key, downloading=True):

    history = build_alert_history(data)

    st.caption(
        f"Confirmation threshold: {MIN_DURATION:.1f} "
        "seconds of continuous congestion."
    )

    st.metric(
        "Confirmed Congestion Alerts",
        len(history)
    )

    if history.empty:

        st.write(
            "No confirmed congestion alerts "
            "in this time range."
        )

    else:

        st.dataframe(
            history,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download Traffic Alert Report",
            history.to_csv(index=False).encode("utf-8-sig"),
            file_name="traffic_alert_report.csv",
            mime="text/csv",
            key=key,
            disabled=not downloading,
            on_click="ignore"
        )


# Display functions
def show_video(filename):

    path = ROOT / filename

    if path.is_file():

        st.video(
            str(path),
            width=280
        )

    else:

        st.warning(f"Video not found: {filename}")


def show_chart(filename, caption):

    path = ROOT / "outputs" / filename

    if path.is_file():

        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )

    else:

        st.warning(f"Chart not found: {filename}")


def show_metrics(items):

    columns = st.columns(len(items))

    for col, (label, value) in zip(columns, items):

        col.metric(label, value)


# Simulation session state
if "sti_replay_running" not in st.session_state:

    st.session_state.sti_replay_running = False

if "sti_replay_time" not in st.session_state:

    st.session_state.sti_replay_time = min_time

if "sti_replay_clock" not in st.session_state:

    st.session_state.sti_replay_clock = None


st.session_state.sti_replay_time = max(
    min_time,
    min(
        max_time,
        st.session_state.sti_replay_time
    )
)


def start_simulation():

    st.session_state.sti_replay_time = min_time
    st.session_state.sti_replay_clock = None
    st.session_state.sti_replay_running = True


def stop_simulation():

    if (
        st.session_state.sti_replay_running
        and st.session_state.sti_replay_clock is not None
    ):

        elapsed = (
            time.monotonic()
            - st.session_state.sti_replay_clock
        )

        st.session_state.sti_replay_time = min(
            max_time,
            min_time + elapsed
        )

    st.session_state.sti_replay_running = False
    st.session_state.sti_replay_clock = None

    st.session_state.sti_manual_time = (
        st.session_state.sti_replay_time
    )


# Traffic map
def show_map(row, level, duration):

    traffic_map = folium.Map(
        location=[
            CAMERAS[0]["latitude"],
            CAMERAS[0]["longitude"]
        ],
        zoom_start=14,
        tiles="OpenStreetMap"
    )

    camera_features = folium.FeatureGroup(
        name="Traffic Cameras"
    )

    for cam in CAMERAS:

        location = [
            cam["latitude"],
            cam["longitude"]
        ]

        active = cam["id"] == "CAM-01"

        color = (
            COLORS.get(level, "gray")
            if active
            else "gray"
        )

        popup = f"""
        <b>{cam['name']}</b><br>
        ID: {cam['id']}<br>
        Location: {cam['location']}<br>
        Mode: Recorded simulation<br>
        """

        if active:

            popup += f"""
            Time: {row['Time']:.3f} s<br>
            Congestion: {level}<br>
            Current Vehicles: {int(row['Current Vehicles'])}<br>
            Traffic Flow: {row['Traffic Flow']:.2f} veh/min<br>
            Average Speed: {speed_label(row)}<br>
            Congestion Score: {score_label(row)}<br>
            State Duration: {duration:.3f} s
            """

        else:

            popup += "Status: No data available"

        folium.Marker(
            location=location,
            tooltip=cam["id"],
            popup=folium.Popup(
                popup,
                max_width=350
            ),
            icon=folium.Icon(
                color=color,
                icon="camera",
                prefix="fa"
            )
        ).add_to(camera_features)

        folium.Circle(
            location=location,
            radius=cam["radius"],
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.25 if active else 0.15,
            weight=2
        ).add_to(camera_features)

    traffic_map.fit_bounds(
        [
            [
                cam["latitude"],
                cam["longitude"]
            ]
            for cam in CAMERAS
        ],
        padding=(50, 50)
    )

    st_folium(
        traffic_map,
        feature_group_to_add=camera_features,
        use_container_width=True,
        height=520,
        key="sti_traffic_map",
        returned_objects=[]
    )


# Camera monitoring status
def show_camera_status(level):

    active = sum(
        cam["data_file"] is not None
        and cam["data_file"].is_file()
        for cam in CAMERAS
    )

    show_metrics([
        ("Total Cameras", len(CAMERAS)),
        ("Cameras With Data", active),
        ("Cameras Without Data", len(CAMERAS) - active)
    ])

    rows = []

    for cam in CAMERAS:

        has_data = (
            cam["data_file"] is not None
            and cam["data_file"].is_file()
        )

        rows.append({
            "Camera ID": cam["id"],
            "Location": cam["location"],
            "Data Status": (
                "Available"
                if has_data
                else "Unavailable"
            ),
            "Congestion": (
                level
                if cam["id"] == "CAM-01"
                else "Unknown"
            ),
            "Monitoring Radius (m)": cam["radius"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch"
    )


# Automatic monitoring refresh
refresh_interval = (
    REFRESH_INTERVAL
    if st.session_state.sti_replay_running
    else None
)


@st.fragment(run_every=refresh_interval)
def traffic_monitoring():

    if st.session_state.sti_replay_running:

        if st.session_state.sti_replay_clock is None:

            st.session_state.sti_replay_clock = (
                time.monotonic()
            )

        elapsed = (
            time.monotonic()
            - st.session_state.sti_replay_clock
        )

        st.session_state.sti_replay_time = min(
            max_time,
            min_time + elapsed
        )

        if st.session_state.sti_replay_time >= max_time:

            st.session_state.sti_replay_running = False
            st.session_state.sti_replay_clock = None
            st.session_state.sti_manual_time = max_time

            st.rerun()

    # Simulation time slider
    if st.session_state.sti_replay_running:

        selected_time = float(
            st.session_state.sti_replay_time
        )

        if max_time > min_time:

            st.session_state.sti_running_time = selected_time

            st.slider(
                "Select Traffic Time (seconds)",
                min_value=min_time,
                max_value=max_time,
                step=0.001,
                format="%.3f",
                key="sti_running_time",
                disabled=True
            )

        status = "Running"

    else:

        if "sti_manual_time" not in st.session_state:

            st.session_state.sti_manual_time = (
                st.session_state.sti_replay_time
            )

        st.session_state.sti_manual_time = max(
            min_time,
            min(
                max_time,
                st.session_state.sti_manual_time
            )
        )

        if max_time > min_time:

            selected_time = st.slider(
                "Select Traffic Time (seconds)",
                min_value=min_time,
                max_value=max_time,
                step=0.001,
                format="%.3f",
                key="sti_manual_time"
            )

        else:

            selected_time = min_time

        st.session_state.sti_replay_time = selected_time

        status = (
            "Completed"
            if selected_time >= max_time
            else "Stopped"
        )

    # Select data for the current simulation time
    timeline = df.loc[
        df["Time"] <= selected_time
    ]

    if timeline.empty:

        timeline = df.iloc[:1]

    row, level, duration = traffic_state(timeline)

    progress = (
        (selected_time - min_time) / (max_time - min_time)
        if max_time > min_time
        else 1.0
    )

    progress = max(
        0.0,
        min(1.0, progress)
    )

    st.progress(progress)

    st.caption(
        f"Simulation {status} | "
        f"Frame time: {row['Time']:.3f} s | "
        f"Progress: {progress:.1%}"
    )

    # Monitoring indicators
    st.subheader("Traffic Monitoring Metrics")

    show_metrics([
        (
            "Current Vehicles",
            int(row["Current Vehicles"])
        ),
        (
            "Average Speed",
            speed_label(row)
        ),
        (
            "Traffic Flow",
            f"{row['Traffic Flow']:.2f} veh/min"
        ),
        (
            "State Duration",
            f"{duration:.3f} s"
        ),
        (
            "Congestion Score",
            score_label(row)
        )
    ])

    # Traffic alert
    if level == "High":

        st.error(
            "High congestion detected at CAM-01."
        )

    elif level == "Moderate":

        st.warning(
            "Moderate congestion detected at CAM-01."
        )

    elif level == "Low":

        st.write(
            "Traffic status: Low congestion."
        )

    elif level == "Pending":

        if selected_time >= max_time:

            st.info(
                "Possible congestion. "
                "Recording ended before confirmation."
            )

        else:

            st.info(
                "Possible congestion. "
                "Waiting for confirmation."
            )

    else:

        st.info(
            "Traffic status unavailable. Insufficient data."
        )

    # Map legend
    st.subheader("Traffic Map")

    st.markdown(
        '<span style="color:green">● Low</span> &nbsp;&nbsp;'
        '<span style="color:orange">● Moderate</span> &nbsp;&nbsp;'
        '<span style="color:red">● High</span> &nbsp;&nbsp;'
        '<span style="color:#4285d4">● Pending</span> &nbsp;&nbsp;'
        '<span style="color:gray">● Unknown / No data</span>',
        unsafe_allow_html=True
    )

    show_map(
        row,
        level,
        duration
    )

    st.subheader("Camera Monitoring Status")

    show_camera_status(level)

    st.subheader("Traffic Alert History")

    show_alert_history(
        timeline,
        "sti_replay_alert_download",
        not st.session_state.sti_replay_running
    )


# Dashboard title
st.title("Smart Traffic Intelligence")

st.caption(
    "Traffic video analysis and recorded monitoring simulation"
)

# Dashboard navigation
overview, video, monitoring, analytics, reports = st.tabs([
    "Overview",
    "Video Analysis",
    "Monitoring",
    "Analytics",
    "Reports"
])


# Overview page
with overview:

    st.subheader("Traffic Overview")

    show_metrics([
        (
            "Total Vehicles",
            int(final_data["Total Vehicles"])
        ),
        (
            "Traffic Flow",
            f"{final_data['Traffic Flow']:.2f} veh/min"
        ),
        (
            "Average Vehicles",
            f"{final_data['Average Vehicles']:.2f}"
        ),
        (
            "Peak Vehicles",
            int(final_data["Peak Vehicles"])
        )
    ])

    st.divider()

    classification, congestion = st.columns(
        2,
        gap="large"
    )

    with classification:

        st.subheader("Vehicle Classification")

        types = [
            "Cars",
            "Trucks",
            "Buses",
            "Motorcycles"
        ]

        counts = pd.DataFrame({
            "Vehicle Type": types,
            "Count": [
                int(final_data[t])
                for t in types
            ]
        })

        st.dataframe(
            counts,
            hide_index=True,
            width="stretch"
        )

        show_metrics([
            (
                "Moving Away",
                int(final_data["Moving Away"])
            ),
            (
                "Moving Toward",
                int(final_data["Moving Toward"])
            )
        ])

    with congestion:

        st.subheader(
            "Congestion at End of Recording"
        )

        row, level, duration = traffic_state(df)

        show_metrics([
            (
                "Congestion Score",
                score_label(row)
            ),
            (
                "Status",
                level
            )
        ])

        score = row.get("Congestion Score")

        if pd.notna(score):

            st.progress(
                max(
                    0.0,
                    min(
                        1.0,
                        float(score) / 100
                    )
                )
            )

        st.caption(
            "Experimental indicator based on vehicle "
            "count and image-plane movement speed. "
            "The status applies a duration threshold."
        )

    st.divider()

    st.subheader("Analysis Information")

    show_metrics([
        (
            "Duration",
            f"{max_time:.2f} sec"
        ),
        (
            "Processed Frames",
            len(df)
        ),
        (
            "Detection Model",
            "YOLO11s"
        ),
        (
            "Tracking Algorithm",
            "BoT-SORT"
        )
    ])


# Video analysis page
with video:

    st.subheader("Traffic Video Comparison")

    _, original_col, processed_col, _ = st.columns(
        [2, 1.5, 1.5, 2],
        gap="small"
    )

    with original_col:

        st.markdown("**Original Video**")

        show_video(
            "data/traffic.mp4"
        )

    with processed_col:

        st.markdown("**Processed Video**")

        show_video(
            "outputs/processed_traffic_web.mp4"
        )

    st.caption(
        "The two video players are independent "
        "of the monitoring replay."
    )


# Monitoring page
with monitoring:

    st.subheader("Recorded Traffic Monitoring")

    st.caption(
        "Simulated camera locations in Kutahya; "
        "not live traffic data. "
        "Speed is measured in pixels per second."
    )

    start_col, stop_col, _ = st.columns(
        [1, 1, 3]
    )

    start_col.button(
        "Start Simulation",
        on_click=start_simulation,
        disabled=st.session_state.sti_replay_running,
        key="sti_start"
    )

    stop_col.button(
        "Stop Simulation",
        on_click=stop_simulation,
        disabled=not st.session_state.sti_replay_running,
        key="sti_stop"
    )

    traffic_monitoring()


# Analytics page
with analytics:

    st.subheader("Traffic Analytics")

    st.caption(
        "Charts generated from the saved traffic dataset."
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        show_chart(
            "vehicle_distribution.png",
            "Vehicle Type Distribution"
        )

    with chart2:

        show_chart(
            "congestion_distribution.png",
            "Traffic Congestion Distribution"
        )

    chart3, chart4 = st.columns(2)

    with chart3:

        show_chart(
            "vehicle_count_over_time.png",
            "Vehicle Count Over Time"
        )

    with chart4:

        show_chart(
            "average_speed_over_time.png",
            "Average Vehicle Speed Over Time"
        )

    chart5, _ = st.columns([2, 1])

    with chart5:

        show_chart(
            "traffic_flow_over_time.png",
            "Traffic Flow Over Time"
        )


# Reports page
with reports:

    st.subheader("Complete Recording Report")

    st.caption(
        "This report covers the entire saved recording, "
        "regardless of the current replay position."
    )

    show_alert_history(
        df,
        "sti_full_alert_download"
    )

    st.divider()

    st.subheader("Traffic Dataset")

    st.dataframe(
        df,
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Traffic Dataset",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="traffic_data.csv",
        mime="text/csv",
        key="sti_dataset_download",
        on_click="ignore"
    )