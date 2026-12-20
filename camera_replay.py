"""Per-camera measurements on a common elapsed-time axis (recorded simulation)."""
from bisect import bisect_right
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Camera:
    location: str
    lat: float
    lon: float
    radius: int


CAMERAS = {
    "CAM-01": Camera("Kütahya City Center", 39.4192, 29.9857, 250),
    "CAM-02": Camera("Northern Traffic Zone", 39.4350, 29.9770, 300),
    "CAM-03": Camera("Eastern Traffic Zone", 39.4200, 30.0150, 200),
}
CAMERA_IDS = tuple(CAMERAS)
COLORS = {"Low": "green", "Moderate": "orange", "High": "red", "Pending": "blue"}
ALERT_LEVELS = ("Moderate", "High")
CONFIRM_MS = 500
NUMERIC = ("Time", "Total Vehicles", "Traffic Flow", "Average Vehicles", "Peak Vehicles",
           "Cars", "Trucks", "Buses", "Motorcycles", "Current Vehicles")
ALERT_COLUMNS = ["Camera ID", "Start Time (s)", "End Time (s)", "Duration (s)",
                 "Congestion Level", "Average Vehicles", "Average Speed (px/s)",
                 "Average Flow (veh/min)"]


@dataclass(frozen=True)
class Frame:
    status: str
    row: object = None
    duration: float = 0.0

    @property
    def color(self):
        return COLORS.get(self.status, "gray")


class Track:
    """Read once. Each frame lookup uses only measurements at or before the playhead."""
    def __init__(self, path, expected_frames=None):
        df = pd.read_csv(path)
        required = set(NUMERIC) | {"Congestion Level", "Average Speed"}
        if df.empty or not required.issubset(df.columns):
            raise ValueError("Missing traffic data or columns.")
        if expected_frames is not None and len(df) != expected_frames:
            raise ValueError("The number of frames does not match this analysis.")
        for col in (*NUMERIC, "Average Speed", "Congestion Score"):
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(df[list(NUMERIC)].to_numpy()).all() or df.Time.min() < 0:
            raise ValueError("Invalid frame measurements.")
        df["Congestion Level"] = df["Congestion Level"].fillna("Unknown")
        self.data = df.sort_values("Time", kind="stable").reset_index(drop=True)
        self.ms = np.rint(self.data.Time.to_numpy() * 1000).astype(np.int64)
        self.first, self.last = int(self.ms[0]) / 1000, int(self.ms[-1]) / 1000
        levels = self.data["Congestion Level"].to_numpy()
        starts = np.r_[0, 1 + np.flatnonzero(levels[1:] != levels[:-1])]
        ends = np.r_[starts[1:] - 1, len(self.ms) - 1]
        self.run_start = np.repeat(starts, ends - starts + 1)
        self.events = []
        for i, j in zip(starts, ends):
            if levels[i] in ALERT_LEVELS and self.ms[j] - self.ms[i] >= CONFIRM_MS:
                self.events.append((i, j, self._event(i, j)))

    def _event(self, i, j):
        part = self.data.iloc[i:j + 1]
        return (self.ms[i] / 1000, self.ms[j] / 1000, (self.ms[j] - self.ms[i]) / 1000,
                part["Congestion Level"].iloc[0], round(part["Current Vehicles"].mean(), 2),
                round(part["Average Speed"].mean(), 2), round(part["Traffic Flow"].mean(), 2))

    def frame(self, seconds):
        ms = round(seconds * 1000)
        if ms < self.ms[0]:
            return Frame("Waiting")
        if ms > self.ms[-1]:
            return Frame("Ended")
        i = bisect_right(self.ms, ms) - 1
        row = self.data.iloc[i]
        status = row["Congestion Level"]
        elapsed = int(self.ms[i] - self.ms[self.run_start[i]])
        if status in ALERT_LEVELS and elapsed < CONFIRM_MS:
            status = "Pending"
        return Frame(status, row, elapsed / 1000)

    def alerts(self, camera_id, seconds=None):
        end = len(self.ms) - 1 if seconds is None else bisect_right(self.ms, round(seconds * 1000)) - 1
        result = []
        for i, j, event in self.events:
            if i > end:
                break
            if j <= end:
                result.append((camera_id, *event))
            elif self.ms[end] - self.ms[i] >= CONFIRM_MS:
                result.append((camera_id, *self._event(i, end)))
        return result


def snapshots(tracks, seconds, unavailable=()):
    return {cid: tracks[cid].frame(seconds) if cid in tracks else
            Frame("Unavailable" if cid in unavailable else "No recording") for cid in CAMERA_IDS}


def alerts_table(tracks, seconds=None):
    events = [event for cid, track in tracks.items() for event in track.alerts(cid, seconds)]
    return pd.DataFrame(sorted(events, key=lambda r: (r[1], r[0])), columns=ALERT_COLUMNS)
