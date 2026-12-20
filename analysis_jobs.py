"""Local video jobs. Streamlit reads snapshots, never half-written output files."""
import csv
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

import cv2
import imageio_ffmpeg

from analysis_history import History, ORIGINAL
from camera_replay import CAMERA_IDS

PROJECT = Path(__file__).resolve().parent
RUNS = PROJECT / ".traffic_runs"
FORMATS = ("mp4", "mov", "avi", "webm", "mkv")
LOG = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


def probe(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("This video could not be opened. Try an H.264 MP4 file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        codec = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little', signed=False)
        if not (0 < fps <= 1000 and 1 <= frames < 1e9 and width > 0 and height > 0):
            raise ValueError("The recording has invalid dimensions, duration or frame rate.")
        if width * height > 4096 * 2160 or width / height > 5:
            raise ValueError("Choose a recording up to 4K with a standard aspect ratio.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("No readable video frames. Choose a different recording.")
        return dict(fps=fps, frames=round(frames), width=width, height=height,
                    codec=codec.decode("ascii", errors="replace").lower())
    finally:
        cap.release()


def encode(source, target, cancel=None):
    """Convert locally without a shell, network protocols or external playlists."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y",
               "-xerror", "-protocol_whitelist", "file", "-i", str(source), "-map", "0:v:0",
               "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(target)]
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    proc.terminate()
                    raise Cancelled()
                time.sleep(0.15)
            if proc.returncode:
                log.seek(0)
                LOG.error("Video encoding failed: %s", log.read(1000))
                raise ValueError("The video could not be converted. Try an intact H.264 MP4.")


class Preview:
    """The temporary upload is private to this session until Start Analysis."""
    def __init__(self, upload):
        self.key = upload.file_id
        self.name = Path(upload.name).name
        self.temp = tempfile.TemporaryDirectory(prefix="traffic-preview-")
        base = Path(self.temp.name)
        ext = Path(self.name).suffix.lower()
        header = bytes(upload.getbuffer()[:12])
        if not (ext.lstrip('.') in FORMATS and
                (header[4:8] == b"ftyp" or header.startswith(b"\x1a\x45\xdf\xa3")
                 or (header[:4] == b"RIFF" and header[8:12] == b"AVI "))):
            raise ValueError("This file is not a supported video. Choose another recording.")
        source = base / ("input" + ext)
        source.write_bytes(upload.getbuffer())
        info = probe(source)
        if ext == ".mp4" and info["codec"] in ("avc1", "h264"):
            self.path = source
        else:
            self.path = base / "preview.mp4"
            encode(source, self.path)
            info = probe(self.path)
        self.info = info

    def line_preview(self, percent):
        cap = cv2.VideoCapture(str(self.path))
        try:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Cannot read the selected recording.")
            h, w = frame.shape[:2]
            scale = min(520 / w, 290 / h)
            image = cv2.resize(frame, (max(1,round(w * scale)), max(1,round(h * scale))))
            y = round(image.shape[0] * percent / 100)
            cv2.line(image, (0, y), (image.shape[1]-1, y), (0,255,0), 2)
            return image
        finally:
            cap.release()


def charts(folder, check):
    import pandas as pd
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    df = pd.read_csv(folder / "traffic_data.csv")
    labels = ["Cars", "Trucks", "Buses", "Motorcycles"]
    totals = df[labels].iloc[-1]
    levels = df["Congestion Level"].value_counts()
    series = [
        ("vehicle_distribution", "Vehicle Type Distribution", totals, None),
        ("congestion_distribution", "Traffic Congestion Distribution", levels, None),
        ("vehicle_count_over_time", "Vehicle Count Over Time", "Current Vehicles", "Number of vehicles"),
        ("average_speed_over_time", "Average Speed Over Time", "Average Speed", "Average speed (px/s)"),
        ("traffic_flow_over_time", "Traffic Flow Over Time", "Traffic Flow", "Vehicles per minute"),
    ]
    for name, title, values, ylabel in series:
        check()
        fig = Figure(figsize=(8, 5.4) if not ylabel else (10, 5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set_title(title, pad=12)
        if ylabel:
            points = df[values].dropna()
            if points.empty:
                ax.text(.5, .5, "No speed measurements", ha="center", va="center")
            else:
                ax.plot(df["Time"], df[values], color="#286680", linewidth=1.5,
                        marker="." if len(points) < 2 else None)
            ax.set(xlabel="Time (seconds)", ylabel=ylabel)
            ax.grid(alpha=.2)
        else:
            counts = values[values > 0]
            if counts.empty:
                ax.text(.5, .5, "No vehicles crossed the counting line", ha="center", va="center")
                ax.set_axis_off()
            else:
                ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
        fig.savefig(folder / "outputs" / (name + ".png"), dpi=160)
        fig.clear()


def validate(folder, expected, check):
    output = folder / "outputs"
    info = probe(output / "processed_traffic_web.mp4")
    with (folder / "traffic_data.csv").open(encoding="utf-8") as stream:
        n = 0
        for n, row in enumerate(csv.DictReader(stream), 1):
            if n % 500 == 0:
                check()
            count = int(row["Total Vehicles"])
            if count != sum(int(row[k]) for k in ("Cars","Trucks","Buses","Motorcycles")):
                raise ValueError("The classification totals do not match.")
    with (output / "crossings.csv").open(encoding="utf-8") as stream:
        crossings = sum(1 for _ in csv.DictReader(stream))
    if not n or n != expected or n != info["frames"] or count != crossings:
        raise ValueError("Incomplete recording or inconsistent results. The previous recording is still active.")


class AnalysisService:
    """One local worker. A complete run is published with a single atomic rename."""
    def __init__(self, storage=RUNS, project=PROJECT):
        self.storage = Path(storage)
        self.history = History(self.storage, project)
        self.lock = threading.Lock()
        self.status = {"state": "idle"}

    def snapshot(self, camera=CAMERA_IDS[0]):
        with self.lock:
            return self.history.current(camera), self.status.copy()

    def overview(self):
        with self.lock:
            return self.history.assignments(), self.status.copy()

    def change(self, action, key, camera=CAMERA_IDS[0]):
        with self.lock:
            if self.status["state"] == "running":
                raise ValueError("Wait for the current analysis to finish or cancel it first.")
            if action == "view":
                self.history.select(key, camera)
            elif action == "delete":
                self.history.set_deleted(key, True)
            elif action == "restore":
                self.history.set_deleted(key, False)
            elif action == "purge":
                return self.history.purge(key)
            else:
                raise ValueError("Unknown history action.")
            self.status = {"state": "idle"}

    def original(self, camera=CAMERA_IDS[0]):
        self.change("view", ORIGINAL, camera)

    def start(self, preview, percent, camera=CAMERA_IDS[0]):
        if camera not in CAMERA_IDS:
            raise ValueError("Unknown camera.")
        with self.lock:
            if self.status["state"] == "running":
                return False
            self.cancelled = threading.Event()
            self.status = dict(state="running", camera_id=camera, phase="Preparing video", progress=0,
                               name=preview.name, frames=0, total=preview.info["frames"],
                               rate=0, eta=None)
            thread = threading.Thread(target=self._run, args=(preview, percent, camera), daemon=True)
            thread.start()
            return True

    def cancel(self):
        with self.lock:
            if self.status["state"] == "running":
                self.cancelled.set()
                self.status.update(phase="Cancelling", eta=None)

    def _run(self, preview, percent, camera):
        def check():
            if self.cancelled.is_set():
                raise Cancelled()

        def update(**values):
            with self.lock:
                check()
                self.status.update(values)

        def progress(n, total, elapsed):
            rate = n / elapsed if elapsed > 0 else 0
            eta = max(0, (total-n)/rate) if n >= 3 and rate else None
            update(phase="Analysing frames", frames=n, total=total, rate=rate, eta=eta,
                   progress=min(94, int(n * 94 / max(1,total))))

        try:
            self.storage.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.storage, prefix="pending-") as tmp:
                folder = Path(tmp) / "recording"
                source = folder / "data" / "traffic.mp4"
                source.parent.mkdir(parents=True)
                shutil.copyfile(preview.path, source)
                update(phase="Loading YOLO11s")
                from test_detection import analyse
                check()
                metrics = analyse(source, preview=False, destination=folder,
                                  progress=progress, line_ratio=percent/100)
                update(phase="Encoding processed video", progress=95, eta=None)
                if metrics["frames"] != preview.info["frames"]:
                    raise ValueError("The video ended early. Please upload an intact recording.")
                output = folder / "outputs"
                encode(output / "processed_traffic.mp4", output / "processed_traffic_web.mp4", self.cancelled)
                update(phase="Updating charts and reports", progress=98)
                charts(folder, check)
                validate(folder, preview.info["frames"], check)
                check()
                # Only the compact, browser-compatible video is needed after validation.
                (output / "processed_traffic.mp4").unlink()
                value = dict(id=uuid.uuid4().hex, name=preview.name, camera_id=camera, percent=percent,
                             portrait=preview.info["height"] > preview.info["width"])
                with self.lock:
                    check()
                    self.history.publish(folder, value)
                    self.status = dict(state="complete", camera_id=camera, name=preview.name, progress=100,
                                       frames=metrics["frames"], count=metrics["count"])
        except Cancelled:
            with self.lock:
                self.status = {"state":"cancelled", "camera_id":camera}
        except Exception as exc:
            LOG.exception("Traffic analysis failed")
            error = str(exc) if isinstance(exc, ValueError) else "Could not finish analysis. Check the model and available disk space."
            with self.lock:
                self.status = dict(state="failed", camera_id=camera, error=error)
