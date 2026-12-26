"""Small data helpers for the Sessions and Review pages (the database module is unchanged)."""
from contextlib import closing

import numpy as np
import pandas as pd

import config
import database as db
from ui import mmss

HIDE = ("session_start", "session_end")


def init():
    with closing(db._conn()) as c:
        c.execute("CREATE TABLE IF NOT EXISTS classes(name TEXT PRIMARY KEY)")
        c.execute("CREATE TABLE IF NOT EXISTS session_meta(session_id TEXT PRIMARY KEY, class_name TEXT)")
        c.commit()


def list_classes():
    with closing(db._conn()) as c:
        return [r[0] for r in c.execute("SELECT name FROM classes ORDER BY name")]


def add_class(name):
    name = name.strip()
    if name:
        with closing(db._conn()) as c:
            c.execute("INSERT OR IGNORE INTO classes(name) VALUES (?)", (name,))
            c.commit()


def delete_class(name):
    with closing(db._conn()) as c:
        c.execute("DELETE FROM classes WHERE name=?", (name,))
        c.execute("DELETE FROM session_meta WHERE class_name=?", (name,))
        c.commit()


def set_session_class(session_id, name):
    with closing(db._conn()) as c:
        if name:
            c.execute("INSERT OR REPLACE INTO session_meta(session_id, class_name) VALUES (?,?)", (session_id, name))
        else:
            c.execute("DELETE FROM session_meta WHERE session_id=?", (session_id,))
        c.commit()


def class_map():
    with closing(db._conn()) as c:
        return dict(c.execute("SELECT session_id, class_name FROM session_meta").fetchall())


def _spark(values, n=24):
    v = np.asarray(values, dtype=float)
    if len(v) <= n:
        return [round(float(x), 1) for x in v] or [0.0]
    return [round(float(p.mean()), 1) for p in np.array_split(v, n)]


def summary():
    """(table, readings, events). One row per session, newest first."""
    rd, ev = db.read_all()
    if rd.empty:
        return pd.DataFrame(), rd, ev
    rows, cmap = [], class_map()
    for sid, g in rd.groupby("session_id", sort=False):
        e = ev[ev["session_id"] == sid]["event_type"]
        t0, t1 = g["ts"].min(), g["ts"].max()
        rows.append({"session_id": sid, "start": t0, "Date": f"{t0:%d %b %Y, %H:%M}", "Class": cmap.get(sid, "Unassigned"),
                     "Duration": mmss((t1 - t0).total_seconds()), "Students": int(g["total"].max()),
                     "Engagement": round(float(g["class_pct"].mean()), 1), "Trend": _spark(g["class_pct"].tolist()),
                     "Lowest": round(float(g["class_pct"].min()), 1), "Highest": round(float(g["class_pct"].max()), 1),
                     "Hands": int((e == "hand_raised").sum()), "Phones": int((e == "phone_detected").sum()),
                     "Events": int((~e.isin(HIDE)).sum())})
    tbl = pd.DataFrame(rows).sort_values("start", ascending=False).reset_index(drop=True)
    return tbl, rd, ev


def add_note(session_id, ts, text):
    with closing(db._conn()) as c:
        c.execute("INSERT INTO events(session_id, ts, event_type, detail, class_pct, image) VALUES (?,?,?,?,?,NULL)",
                  (session_id, pd.Timestamp(ts).isoformat(timespec="seconds"), "teacher_note", text.strip(), None))
        c.commit()


def delete_session(session_id):
    vids, imgs = db.delete_recordings(session_id)
    for v in vids:
        (config.REC_DIR / v).unlink(missing_ok=True)
    for im in imgs:
        (config.REC_DIR / "snaps" / im).unlink(missing_ok=True)
    with closing(db._conn()) as c:
        c.execute("DELETE FROM readings WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM events WHERE session_id=?", (session_id,))
        c.commit()


def nearest_index(ts_series, t):
    return int(np.abs((ts_series - pd.Timestamp(t)).dt.total_seconds().to_numpy()).argmin())


def phone_intervals(ev, t_end):
    out, start = [], None
    for r in ev.sort_values("ts").itertuples():
        if r.event_type == "phone_detected" and start is None:
            start = r.ts
        elif r.event_type == "phone_cleared" and start is not None:
            out.append((start, r.ts))
            start = None
    if start is not None:
        out.append((start, t_end))
    d = pd.DataFrame(out, columns=["start", "end"])
    return d.astype({"start": "datetime64[ns]", "end": "datetime64[ns]"})
