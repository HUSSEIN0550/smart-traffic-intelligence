"""SQLite catalogue of completed recordings. Source and result files stay on disk."""
import csv
from contextlib import contextmanager, closing
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import re
import shutil
import sqlite3
import uuid

from camera_replay import CAMERA_IDS

LOG = logging.getLogger(__name__)
RUN_ID = re.compile("[0-9a-f]{32}")
ORIGINAL = "original"
FILES = {
    "video": "outputs/processed_traffic_web.mp4",
    "traffic": "traffic_data.csv",
    "crossings": "outputs/crossings.csv",
}
REQUIRED = (*FILES.values(), "data/traffic.mp4", "outputs/processing_metrics.json",
            *("outputs/" + name + ".png" for name in (
                "vehicle_distribution", "congestion_distribution", "average_speed_over_time",
                "traffic_flow_over_time", "vehicle_count_over_time")))
SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL, saved TEXT NOT NULL,
    percent REAL NOT NULL, portrait INTEGER, frames INTEGER NOT NULL,
    duration REAL NOT NULL, vehicles INTEGER NOT NULL, cars INTEGER NOT NULL,
    trucks INTEGER NOT NULL, buses INTEGER NOT NULL, motorcycles INTEGER NOT NULL,
    flow REAL NOT NULL, congestion TEXT NOT NULL, score REAL, removed TEXT,
    CHECK (vehicles = cars + trucks + buses + motorcycles),
    CHECK (id <> 'original' OR removed IS NULL)
);
CREATE INDEX IF NOT EXISTS by_date ON analyses(removed, saved DESC);
CREATE TABLE IF NOT EXISTS camera_assignments (
    camera_id TEXT PRIMARY KEY NOT NULL,
    analysis_id TEXT UNIQUE REFERENCES analyses(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS settings (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    active TEXT REFERENCES analyses(id) ON DELETE SET NULL
);
"""


def read_json(path):
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (ValueError, OSError):
            LOG.warning("Unreadable metadata in %s", path)
    return {}


def complete(folder):
    return all((folder / rel).is_file() and (folder / rel).stat().st_size for rel in REQUIRED)


def describe(folder, run_id, metadata):
    """Summarize validated outputs once, never on each UI refresh."""
    if not complete(folder):
        raise ValueError("Some recording files are missing.")
    metrics = read_json(folder / "outputs/processing_metrics.json")
    csv_path = folder / FILES["traffic"]
    frames = 0
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for frames, last in enumerate(csv.DictReader(stream), 1):
            pass
    if not frames or frames != metrics["frames"] or int(last["Total Vehicles"]) != metrics["count"]:
        raise ValueError("The saved results are incomplete.")
    with (folder / FILES["crossings"]).open(encoding="utf-8-sig", newline="") as stream:
        if sum(1 for _ in csv.DictReader(stream)) != metrics["count"]:
            raise ValueError("Inconsistent crossing totals.")
    saved = metadata.get("saved") or datetime.fromtimestamp(csv_path.stat().st_mtime).isoformat()
    saved = datetime.fromisoformat(saved).isoformat(timespec="microseconds")
    name = metadata.get("name") or ("traffic.mp4" if run_id == ORIGINAL else "Recording " + run_id[:8])
    return dict(id=run_id, name=str(name), saved=saved, portrait=metadata.get("portrait"),
                percent=float(metadata.get("percent", metrics.get("line_percent", 76.4))),
                frames=frames, duration=float(last["Time"]), vehicles=int(last["Total Vehicles"]),
                cars=int(last["Cars"]), trucks=int(last["Trucks"]), buses=int(last["Buses"]),
                motorcycles=int(last["Motorcycles"]), flow=float(last["Traffic Flow"]),
                congestion=last["Congestion Level"], score=float(last["Congestion Score"])
                if last.get("Congestion Score") else None)


class History:
    def __init__(self, storage, project, legacy_names=None):
        self.root = Path(storage).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.project = Path(project).resolve()
        self.db = self.root / "history.sqlite3"
        with self.connect() as db:
            db.executescript(SCHEMA)
        with self.connect(write=True) as db:
            if "recorded_for" not in {r["name"] for r in db.execute("PRAGMA table_info(analyses)")}:
                db.execute("ALTER TABLE analyses ADD COLUMN recorded_for TEXT")
            if "sample_note" not in {r["name"] for r in db.execute("PRAGMA table_info(analyses)")}:
                db.execute("ALTER TABLE analyses ADD COLUMN sample_note TEXT")
        self.import_existing(legacy_names or {})
        with self.connect(write=True) as db:
            legacy = db.execute("SELECT active FROM settings").fetchone()[0] or ORIGINAL
            for camera in CAMERA_IDS:
                key = legacy if camera == CAMERA_IDS[0] else None
                db.execute("""INSERT OR IGNORE INTO camera_assignments(camera_id,analysis_id)
                              VALUES (?, (SELECT id FROM analyses WHERE id=? AND removed IS NULL))""",
                           (camera, key))
            db.execute("UPDATE analyses SET recorded_for=? WHERE id=?", (CAMERA_IDS[0], ORIGINAL))

    @contextmanager
    def connect(self, write=False):
        # A worker and Streamlit sessions may run on different threads.
        with closing(sqlite3.connect(self.db, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.create_function("fold", 1, str.casefold)
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db

    def path(self, key):
        if key == ORIGINAL:
            return self.project
        if not isinstance(key, str) or not RUN_ID.fullmatch(key):
            raise ValueError("Invalid recording ID.")
        path = self.root / key
        if path.resolve() != path or path.is_symlink():
            raise ValueError("Invalid recording folder.")
        return path

    @staticmethod
    def insert(db, row):
        db.execute("""INSERT INTO analyses
            (id,name,saved,percent,portrait,frames,duration,vehicles,cars,trucks,buses,
             motorcycles,flow,congestion,score)
            VALUES (:id,:name,:saved,:percent,:portrait,:frames,:duration,:vehicles,:cars,
                    :trucks,:buses,:motorcycles,:flow,:congestion,:score)""", row)

    def import_existing(self, names):
        """Import pre-SQLite output once, also recovering completed folders after interruption."""
        old = read_json(self.root / "active.json")
        with self.connect(write=True) as db:
            known = {r[0] for r in db.execute("SELECT id FROM analyses")}
            folders = [ORIGINAL] + [p.name for p in self.root.iterdir() if RUN_ID.fullmatch(p.name)]
            for key in folders:
                if key in known:
                    continue
                try:
                    folder = self.path(key)
                    info = read_json(folder / "recording.json")
                    if key == old.get("id"):
                        info = {**old, **info}
                    if key in names:
                        info.setdefault("name", names[key])
                    self.insert(db, describe(folder, key, info))
                    if info.get("camera_id") in CAMERA_IDS:
                        db.execute("UPDATE analyses SET recorded_for=? WHERE id=?", (info["camera_id"], key))
                except (ValueError, KeyError, OSError, TypeError, csv.Error, sqlite3.IntegrityError):
                    LOG.warning("Skipped incomplete recording %s", key)
            if not db.execute("SELECT 1 FROM settings").fetchone():
                selected = db.execute("SELECT id FROM analyses WHERE id=? AND removed IS NULL",
                                      (old.get("id"),)).fetchone()
                db.execute("INSERT INTO settings VALUES(1,?)", (selected[0] if selected else None,))

    def publish(self, pending, info):
        """Commit the new catalogue row and active selection together after validation."""
        camera = info.get("camera_id", CAMERA_IDS[0])
        if camera not in CAMERA_IDS:
            raise ValueError("Unknown camera.")
        info = dict(info, camera_id=camera, saved=datetime.now().isoformat(timespec="microseconds"))
        dest = self.path(info["id"])
        if info["id"] == ORIGINAL or dest.exists():
            raise ValueError("Duplicate recording.")
        row = describe(pending, info["id"], info)
        (pending / "recording.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        moved = False
        try:
            with self.connect(write=True) as db:
                self.insert(db, row)
                db.execute("UPDATE analyses SET recorded_for=? WHERE id=?", (camera, info["id"]))
                self._assign(db, camera, info["id"])
                pending.rename(dest)
                moved = True
        except Exception:
            if moved:
                dest.rename(pending)
            raise

    @staticmethod
    def _assign(db, camera, key):
        if camera not in CAMERA_IDS:
            raise ValueError("Unknown camera.")
        if key is not None:
            owner = db.execute("SELECT camera_id FROM camera_assignments WHERE analysis_id=?", (key,)).fetchone()
            if owner and owner[0] != camera:
                raise ValueError(f"Already assigned to {owner[0]}. Detach it there first.")
        db.execute("UPDATE camera_assignments SET analysis_id=? WHERE camera_id=?", (key, camera))
        # Keep the legacy CAM-01 pointer readable by older releases.
        if camera == CAMERA_IDS[0]:
            db.execute("UPDATE settings SET active=?", (None if key == ORIGINAL else key,))

    def assignments(self):
        with self.connect() as db:
            rows = db.execute("""SELECT c.camera_id, a.* FROM camera_assignments c
                                LEFT JOIN analyses a ON a.id=c.analysis_id AND a.removed IS NULL
                                ORDER BY c.camera_id""")
            return {r["camera_id"]: (dict(r) if r["id"] else None) for r in rows}

    def current(self, camera=CAMERA_IDS[0]):
        return self.assignments()[camera] or {}

    def search(self, query="", start=None, end=None, trash=False):
        predicates = ["removed IS NOT NULL" if trash else "removed IS NULL"]
        args = []
        if query.strip():
            predicates.append("instr(fold(name), ?) > 0")
            args.append(query.strip().casefold())
        if start:
            predicates.append("saved >= ?")
            args.append(start.isoformat())
        if end:
            predicates.append("saved < ?")
            args.append((end + timedelta(days=1)).isoformat())
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM analyses WHERE " + " AND ".join(predicates) + " ORDER BY saved DESC, id", args)]

    def get(self, key, trash=False):
        with self.connect() as db:
            row = db.execute("SELECT * FROM analyses WHERE id=?", (key,)).fetchone()
        if not row or (row["removed"] is not None) != trash:
            raise ValueError("This entry has changed. Refresh the history and try again.")
        return dict(row)

    def select(self, key, camera=CAMERA_IDS[0]):
        with self.connect(write=True) as db:
            if key is not None:
                row = db.execute("SELECT 1 FROM analyses WHERE id=? AND removed IS NULL", (key,)).fetchone()
                if not row or not complete(self.path(key)):
                    raise ValueError("Recording unavailable. The current selection has not changed.")
            self._assign(db, camera, key)

    def set_deleted(self, key, deleted):
        if key == ORIGINAL:
            raise ValueError("The original recording is protected.")
        with self.connect(write=True) as db:
            stamp = datetime.now().isoformat() if deleted else None
            changed = db.execute("""UPDATE analyses SET removed=? WHERE id=?
                                 AND (removed IS NULL)=?""", (stamp, key, int(deleted)))
            if not changed.rowcount:
                raise ValueError("This entry has already changed.")
            if deleted:
                owner = db.execute("SELECT camera_id FROM camera_assignments WHERE analysis_id=?", (key,)).fetchone()
                if owner:
                    self._assign(db, owner[0], None)

    def purge(self, key):
        """Only remove a confirmed, trashed upload inside the managed recording directory."""
        if key == ORIGINAL:
            raise ValueError("The original recording is protected.")
        path = self.path(key)
        target = self.root / ("purge-" + uuid.uuid4().hex)
        moved = False
        try:
            with self.connect(write=True) as db:
                row = db.execute("DELETE FROM analyses WHERE id=? AND removed IS NOT NULL", (key,))
                if not row.rowcount:
                    raise ValueError("Only recordings in Trash can be deleted permanently.")
                if path.exists():
                    if not path.is_dir() or path.resolve().parent != self.root:
                        raise ValueError("Invalid recording folder.")
                    path.rename(target)
                    moved = True
        except Exception:
            if moved:
                target.rename(path)
            raise
        if moved:
            if target.resolve() != target or target.parent != self.root:
                raise ValueError("Invalid recording folder.")
            try:
                shutil.rmtree(target)
            except OSError:
                LOG.exception("Could not finish removing %s", target)
                return "The entry was removed, but some files are still on disk."

