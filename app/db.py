"""SQLite history for detected scenes and cached LLM cards."""
import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCENE_COLUMNS = ["id", "image_path", "image_name", "created_at", "model", "conf",
                 "pear_threshold", "counts", "detections", "note"]


class HistoryDB:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self):
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def _init(self):
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS scenes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    model TEXT NOT NULL,
                    conf REAL,
                    pear_threshold REAL,
                    counts_json TEXT NOT NULL,
                    detections_json TEXT NOT NULL,
                    thumbnail BLOB,
                    note TEXT
                );
                CREATE TABLE IF NOT EXISTS cards (
                    cache_key TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def add_scene(self, image_path, model, conf, pear_threshold, counts, detections,
                  thumbnail=None, note=""):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as con:
            cur = con.execute(
                """INSERT INTO scenes
                   (image_path, image_name, created_at, model, conf, pear_threshold,
                    counts_json, detections_json, thumbnail, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (str(image_path), Path(image_path).name, now, model, conf,
                 pear_threshold, json.dumps(counts, ensure_ascii=False),
                 json.dumps(detections, ensure_ascii=False), thumbnail, note),
            )
            return cur.lastrowid

    def list_scenes(self, limit=200):
        with self._connect() as con:
            rows = con.execute(
                "SELECT id, image_path, image_name, created_at, model, conf, "
                "pear_threshold, counts_json, note FROM scenes "
                "ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["counts"] = json.loads(d.pop("counts_json") or "{}")
            out.append(d)
        return out

    def get_scene(self, scene_id):
        with self._connect() as con:
            r = con.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["counts"] = json.loads(d.pop("counts_json") or "{}")
        d["detections"] = json.loads(d.pop("detections_json") or "[]")
        return d

    def delete_scene(self, scene_id):
        with self._connect() as con:
            con.execute("DELETE FROM scenes WHERE id = ?", (scene_id,))

    def export(self, path, fmt="csv"):
        scenes = [self.get_scene(r["id"]) for r in self.list_scenes(limit=100000)]
        path = Path(path)
        if fmt == "json":
            payload = []
            for s in scenes:
                s = dict(s)
                s.pop("thumbnail", None)
                payload.append(s)
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                            encoding="utf-8")
            return path
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["id", "created_at", "image", "model", "conf", "apple",
                        "banana", "orange", "pear", "note", "detections_json"])
            for s in scenes:
                c = s["counts"]
                w.writerow([s["id"], s["created_at"], s["image_path"], s["model"],
                            s["conf"], c.get("apple", 0), c.get("banana", 0),
                            c.get("orange", 0), c.get("pear", 0), s["note"],
                            json.dumps(s["detections"], ensure_ascii=False)])
        return path

    def get_card(self, cache_key):
        with self._connect() as con:
            r = con.execute("SELECT payload_json FROM cards WHERE cache_key = ?",
                            (cache_key,)).fetchone()
        return json.loads(r["payload_json"]) if r else None

    def put_card(self, cache_key, payload):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO cards (cache_key, created_at, payload_json) "
                "VALUES (?, ?, ?)",
                (cache_key, now, json.dumps(payload, ensure_ascii=False)),
            )
