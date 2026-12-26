import altair as alt
import pandas as pd
import streamlit as st

import config
import database as db
import session_store as store
import ui
from analytics import build_pdf, build_report
from emotion_page import analytics_panel
from ui import ACCENT, ESTIMATE_NOTE, EVENT_STYLE, mmss

ss = st.session_state
HIDE = store.HIDE
TRACKS = ["Hand raised", "Phone visible", "Question", "Engagement shifts", "Teacher notes"]
POINT_TRACK = {"hand_raised": "Hand raised", "question_asked": "Question", "engagement_drop": "Engagement shifts",
               "engagement_rise": "Engagement shifts", "teacher_note": "Teacher notes"}


def load(sid):
    df, ev = db.read_session(sid), db.read_events(sid)
    df["ts"], ev["ts"] = pd.to_datetime(df["ts"]), pd.to_datetime(ev["ts"])
    return df, ev


@st.cache_data(show_spinner=False)
def pdf_bytes(sid, n_readings, n_events):
    df, ev = load(sid)
    return build_pdf(sid, df, ev)


def set_seek(key, seconds):
    ss[key] = seconds


def jump(key, idxs, step):
    cur = ss.get(key, 0)
    nxt = [i for i in idxs if (i > cur if step > 0 else i < cur)]
    if nxt:
        ss[key] = nxt[0] if step > 0 else nxt[-1]


# ------------------------------------------------------------ timeline pieces
def _dt(t):
    return alt.DateTime(year=t.year, month=t.month, date=t.day, hours=t.hour, minutes=t.minute, seconds=t.second)


def tracks_charts(df, ev, play_t):
    t_a, t_b = df["ts"].min(), df["ts"].max()
    if t_a == t_b:
        t_b = t_a + pd.Timedelta(seconds=1)
    xs = alt.Scale(domain=[_dt(t_a), _dt(t_b)])
    xax = alt.Axis(format="%H:%M:%S", title=None)
    rule = alt.Chart(pd.DataFrame({"ts": [play_t]})).mark_rule(color="#EEF5EF", strokeWidth=1.6).encode(
        x=alt.X("ts:T", scale=xs))
    base = alt.Chart(df)
    ypct = alt.Scale(domain=[0, 100])
    area = base.mark_area(opacity=0.15, color=ACCENT).encode(
        x=alt.X("ts:T", scale=xs, axis=xax),
        y=alt.Y("class_pct:Q", title="Engagement %", scale=ypct, axis=alt.Axis(minExtent=141, tickCount=4)))
    line = base.mark_line(color=ACCENT, strokeWidth=2.4, interpolate="monotone").encode(
        x=alt.X("ts:T", scale=xs, axis=xax),
        y=alt.Y("class_pct:Q", title="Engagement %", scale=ypct, axis=alt.Axis(minExtent=141, tickCount=4)))
    top = (area + line + rule).properties(height=170)

    pts = ev[ev["event_type"].isin(POINT_TRACK)].copy()
    pts["Track"] = pts["event_type"].map(POINT_TRACK)
    pts["Event"] = pts["event_type"].map(lambda k: EVENT_STYLE[k][0])
    pts["When"] = pts["ts"].map(lambda t: mmss((t - t_a).total_seconds()))
    pts = pts[["ts", "Track", "Event", "When", "detail"]]
    keys = ("hand_raised", "question_asked", "engagement_drop", "engagement_rise", "teacher_note")
    y = alt.Y("Track:N", sort=TRACKS, scale=alt.Scale(domain=TRACKS), axis=alt.Axis(title=None, minExtent=165, labelLimit=140))
    marks = alt.Chart(pts).mark_point(filled=True, size=120, opacity=1).encode(
        x=alt.X("ts:T", scale=xs, axis=xax), y=y,
        color=alt.Color("Event:N", legend=None, scale=alt.Scale(domain=[EVENT_STYLE[k][0] for k in keys],
                                                              range=[EVENT_STYLE[k][2] for k in keys])),
        tooltip=["When", "Event", "detail"])
    phone_rows = store.phone_intervals(ev, t_b)
    phone_rows["Track"] = "Phone visible"
    bars = alt.Chart(phone_rows).mark_bar(height=12, cornerRadius=3, color="#F472B6").encode(
        x=alt.X("start:T", scale=xs), x2="end:T", y=y)
    return top, (bars + marks + rule).properties(height=150)


def inspector(df, ev, pick, t0):
    r = df.iloc[pick]
    back = df["class_pct"].iloc[max(0, pick - 10)]
    d = r["class_pct"] - back
    st.markdown(ui.big_kpi(f"Engagement at {mmss(r['elapsed'])}", f"{r['class_pct']:.0f}%", ui.pct_colour(r["class_pct"]),
                           f"{d:+.0f} vs 30 s earlier", ui.GOOD if d >= 0 else ui.BAD), unsafe_allow_html=True)
    st.markdown(ui.tile_grid([("Engaged", int(r["engaged"]), ui.GOOD), ("Partial", int(r["partial"]), ui.WARN),
                              ("Disengaged", int(r["disengaged"]), ui.BAD), ("Hands", int(r["hands"]), "#C4B5FD"),
                              ("Phones", int(r["phones"]), "#F472B6"), ("Students", int(r["total"]), "#7DD3FC")]),
                unsafe_allow_html=True)
    near = ev[((ev["ts"] - r["ts"]).abs() <= pd.Timedelta(seconds=15)) & ~ev["event_type"].isin(HIDE)]
    st.markdown('<div class="sec">Within 15 seconds</div>', unsafe_allow_html=True)
    st.markdown(ui.feed_html(near, t0=t0) if len(near) else '<div class="note">No events near this moment.</div>',
                unsafe_allow_html=True)


def recording_panel(sid, ev, t0, play_t):
    recs = db.read_recordings(sid)
    if len(recs):
        recs = recs[recs["filename"].map(lambda f: (config.REC_DIR / f).exists())].reset_index(drop=True)
    if recs.empty:
        st.markdown(ui.idle_card("No video was saved for this session, so counts and events are shown. "
                                 "Switch on Record before you start a session to keep key-moment video."),
                    unsafe_allow_html=True)
        return
    i = 0
    if len(recs) > 1:
        i = st.selectbox("Recording part", range(len(recs)),
                         format_func=lambda k: f"Part {k + 1} (started {recs.loc[k, 'start_ts'][11:19]})")
    r = recs.loc[i]
    path = config.REC_DIR / r["filename"]
    vstart = pd.to_datetime(r["start_ts"])
    vend = pd.to_datetime(r["end_ts"]) if pd.notna(r["end_ts"]) else pd.Timestamp.max
    key = f"seek_{sid}_{r['id']}"
    st.video(str(path), start_time=int(ss.get(key, 0)))
    b = st.columns(4)
    b[0].button("From the start", key=f"start_{key}", on_click=set_seek, args=(key, 0))
    b[1].button("Play from playhead", key=f"ph_{key}", on_click=set_seek,
                args=(key, max(int((play_t - vstart).total_seconds()), 0)))
    with open(path, "rb") as f:
        b[2].download_button("Download video", f.read(), file_name=r["filename"], mime="video/mp4")
    if b[3].button("Delete video", key=f"del_{key}"):
        vids, imgs = db.delete_recordings(sid)
        for v in vids:
            (config.REC_DIR / v).unlink(missing_ok=True)
        for im in imgs:
            (config.REC_DIR / "snaps" / im).unlink(missing_ok=True)
        st.rerun()
    moments = ev[ev["image"].notna()] if len(ev) else ev
    with st.expander("Key-moment snapshots", expanded=False):
        cols, shown = st.columns(4), 0
        for _, e in moments.iterrows():
            img = config.REC_DIR / "snaps" / str(e["image"])
            off = (e["ts"] - vstart).total_seconds()
            if not img.exists() or off < 0 or e["ts"] > vend:
                continue
            with cols[shown % 4]:
                st.image(str(img), caption=f"{mmss(off)} · {EVENT_STYLE[e['event_type']][0]}", use_container_width=True)
                st.button("Play from here", key=f"play_{e['id']}", on_click=set_seek, args=(key, max(int(off) - 3, 0)))
            shown += 1
        if shown == 0:
            st.caption("No snapshots yet. They are saved when a hand is raised, a phone appears, or engagement changes while recording.")


# ------------------------------------------------------------------ the page
def review_page(pages):
    ui.hero("Review", "A session as a timeline: what happened, when, and how engagement changed")
    cmap, cls = store.class_map(), ss.get("class_name", "All classes")
    sessions = [s for s in db.list_sessions() if cls == "All classes" or cmap.get(s) == cls]
    if not sessions:
        st.markdown(ui.idle_card("No sessions for this class yet. Start one on the Live page."), unsafe_allow_html=True)
        return
    want = ss.get("review_sid")
    sid = st.selectbox("Session", sessions, index=sessions.index(want) if want in sessions else 0,
                       format_func=lambda s: f"{s[:16]}  ·  {cmap.get(s, 'Unassigned')}")
    ss["review_sid"] = sid
    df, ev = load(sid)
    t0 = min(df["ts"].min(), ev["ts"].min()) if len(ev) else df["ts"].min()
    df["elapsed"] = (df["ts"] - t0).dt.total_seconds()
    shown = ev[~ev["event_type"].isin(HIDE)]
    hi, lo = df.loc[df["class_pct"].idxmax()], df.loc[df["class_pct"].idxmin()]
    safe = sid.replace(":", "-").replace(" ", "_")

    h = st.columns([5, 1.2, 1.4])
    h[0].markdown(f'<div class="pg-t" style="font-size:1.15rem">Session {sid[:16]}</div><div class="pg-s">'
                  f'{mmss((df["ts"].max() - t0).total_seconds())} · up to {int(df["total"].max())} students</div>',
                  unsafe_allow_html=True)
    h[1].download_button("CSV", df.to_csv(index=False), file_name=f"readings_{safe}.csv")
    h[2].download_button("PDF report", pdf_bytes(sid, len(df), len(ev)), file_name=f"report_{safe}.pdf", mime="application/pdf")

    n = ev["event_type"].value_counts() if len(ev) else {}
    k = st.columns(5)
    k[0].metric("Average engagement", f"{df['class_pct'].mean():.0f}%")
    k[1].metric(f"Highest (at {mmss(hi['elapsed'])})", f"{hi['class_pct']:.0f}%")
    k[2].metric(f"Lowest (at {mmss(lo['elapsed'])})", f"{lo['class_pct']:.0f}%")
    k[3].metric("Hand raises", n.get("hand_raised", 0))
    k[4].metric("Phone detections", n.get("phone_detected", 0))
    if len(df) < 5:
        st.warning("Insufficient data: this session has fewer than 5 readings, so the numbers may not be reliable.")

    t_time, t_over, t_stu, t_ana, t_notes, t_rep = st.tabs(["Timeline", "Overview", "Students", "Analytics", "Notes", "Report"])

    # ---------------- Timeline ----------------
    with t_time:
        top, ctrl, trk = st.container(), st.container(), st.container()
        key = f"ph_{sid}"
        ss.setdefault(key, 0)
        ss[key] = min(ss[key], len(df) - 1)
        idxs = sorted({store.nearest_index(df["ts"], t) for t in shown["ts"]})
        with ctrl:
            c = st.columns([1.7, 1.5, 6])
            c[0].button("Previous event", key=f"prev_{sid}", on_click=jump, args=(key, idxs, -1), icon=":material/skip_previous:")
            c[1].button("Next event", key=f"next_{sid}", on_click=jump, args=(key, idxs, 1), icon=":material/skip_next:")
            if len(df) > 1:
                pick = c[2].select_slider("Playhead (mm:ss)", options=list(range(len(df))),
                                          format_func=lambda i: mmss(df["elapsed"].iloc[i]), key=key)
            else:
                pick = 0
        play_t = df["ts"].iloc[pick]
        with top:
            left, right = st.columns([3, 2], gap="large")
            with left:
                recording_panel(sid, ev, t0, play_t)
            with right:
                inspector(df, ev, pick, t0)
        with trk:
            a, b = tracks_charts(df, ev, play_t)
            st.altair_chart(a, use_container_width=True)
            st.altair_chart(b, use_container_width=True)
            st.markdown('<div class="sec">Event log</div>', unsafe_allow_html=True)
            present = [EVENT_STYLE[x][0] for x in EVENT_STYLE if x in set(shown["event_type"])]
            if present:
                chosen = st.pills("Filter events", present, selection_mode="multi", default=present, key=f"pill_{sid}")
                rows = shown[shown["event_type"].map(lambda x: EVENT_STYLE[x][0]).isin(chosen or [])]
                with st.container(height=360):
                    st.markdown(ui.feed_html(rows, t0=t0) if len(rows) else "No events selected.", unsafe_allow_html=True)
            else:
                st.info("No events were recorded for this session.")

    # ---------------- Overview ----------------
    with t_over:
        st.markdown(f"**Session story:** engagement started at **{df['class_pct'].iloc[0]:.0f}%**, was lowest at "
                    f"**{lo['class_pct']:.0f}%** ({mmss(lo['elapsed'])}) and highest at **{hi['class_pct']:.0f}%** "
                    f"({mmss(hi['elapsed'])}). It dropped {n.get('engagement_drop', 0)} time(s) and recovered "
                    f"{n.get('engagement_rise', 0)} time(s).")
        st.markdown('<div class="sec">Engagement over time, with events</div>', unsafe_allow_html=True)
        line = alt.Chart(df).mark_line(color=ACCENT, strokeWidth=2.5, interpolate="monotone").encode(
            x=alt.X("ts:T", title="Time", axis=alt.Axis(format="%H:%M:%S")),
            y=alt.Y("class_pct:Q", title="Engagement %", scale=alt.Scale(domain=[0, 100])))
        chart = line
        marks = ev[ev["event_type"].isin(POINT_TRACK)].copy()
        if len(marks):
            marks = pd.merge_asof(marks.sort_values("ts"), df[["ts", "class_pct"]].rename(columns={"class_pct": "y"}).sort_values("ts"),
                                  on="ts", direction="nearest")
            marks["Event"] = marks["event_type"].map(lambda x: EVENT_STYLE[x][0])
            marks["When"] = marks["ts"].map(lambda t: mmss((t - t0).total_seconds()))
            dom = [EVENT_STYLE[x][0] for x in EVENT_STYLE]
            chart = line + alt.Chart(marks).mark_point(size=150, filled=True, opacity=0.95).encode(
                x="ts:T", y="y:Q", color=alt.Color("Event:N", scale=alt.Scale(domain=dom, range=[EVENT_STYLE[x][2] for x in EVENT_STYLE])),
                tooltip=["When", "Event", "detail"])
        st.altair_chart(chart.properties(height=320), use_container_width=True)
        s = df.set_index("ts")
        rule = "1min" if (s.index.max() - s.index.min()).total_seconds() > 600 else "10s"
        a, b = st.columns(2)
        with a:
            st.markdown('<div class="sec">Students per level</div>', unsafe_allow_html=True)
            st.line_chart(s[["engaged", "partial", "disengaged"]].resample(rule).mean().dropna(),
                          color=["#6EE7A8", "#FB923C", "#FF7B7B"])
        with b:
            st.markdown('<div class="sec">Hands raised and phones</div>', unsafe_allow_html=True)
            st.line_chart(s[["hands", "phones"]].resample(rule).max().dropna(), color=["#C4B5FD", "#F472B6"])

    # ---------------- Students (the class as a group) ----------------
    with t_stu:
        st.caption("The class as a group. Individual students are never identified or stored.")
        total_sr = max(int(df["total"].sum()), 1)
        k2 = st.columns(4)
        k2[0].metric("Average class size", f"{df['total'].mean():.1f}")
        k2[1].metric("Student-time engaged", f"{df['engaged'].sum() / total_sr * 100:.0f}%")
        k2[2].metric("Readings with a raised hand", f"{(df['hands'] > 0).mean() * 100:.0f}%")
        k2[3].metric("Readings with a phone", f"{(df['phones'] > 0).mean() * 100:.0f}%")
        names = ["engaged", "partial", "disengaged"]
        cols = ["#6EE7A8", "#FB923C", "#FF7B7B"]
        lv = df.melt(id_vars="ts", value_vars=names, var_name="Level", value_name="Students")
        st.markdown('<div class="sec">Students per level over time</div>', unsafe_allow_html=True)
        st.altair_chart(alt.Chart(lv).mark_area(opacity=0.9).encode(
            x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M:%S")), y=alt.Y("Students:Q", stack=True),
            color=alt.Color("Level:N", scale=alt.Scale(domain=names, range=cols), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Level", "Students"]).properties(height=260), use_container_width=True)
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown('<div class="sec">Share of student-time at each level</div>', unsafe_allow_html=True)
            sh = pd.DataFrame({"Level": names, "Percent": [df[n_].sum() / total_sr * 100 for n_ in names]})
            st.altair_chart(alt.Chart(sh).mark_bar().encode(
                x=alt.X("Level:N", sort=names, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Percent:Q", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Level:N", scale=alt.Scale(domain=names, range=cols), legend=None),
                tooltip=["Level", alt.Tooltip("Percent:Q", format=".0f")]).properties(height=220), use_container_width=True)
        with b:
            st.markdown('<div class="sec">Students seen over time</div>', unsafe_allow_html=True)
            st.line_chart(df.set_index("ts")[["total"]], color=["#7DD3FC"])

    # ---------------- Analytics ----------------
    with t_ana:
        analytics_panel(sid)

    # ---------------- Notes ----------------
    with t_notes:
        st.caption("Notes explain the numbers, for example 'switched to group work'. They appear on the timeline.")
        with st.form(f"note_{sid}", clear_on_submit=True):
            text = st.text_area("What was happening in class?", placeholder="e.g. Started a group activity")
            at = st.select_slider("Attach to time", options=list(range(len(df))), value=ss.get(key, 0) if len(df) > 1 else 0,
                                  format_func=lambda i: mmss(df["elapsed"].iloc[i])) if len(df) > 1 else 0
            if st.form_submit_button("Add note", type="primary") and text.strip():
                store.add_note(sid, df["ts"].iloc[at], text)
                st.rerun()
        notes = ev[ev["event_type"] == "teacher_note"]
        st.markdown(ui.feed_html(notes, t0=t0) if len(notes) else '<div class="note">No notes yet.</div>',
                    unsafe_allow_html=True)

    # ---------------- Report ----------------
    with t_rep:
        st.caption(ESTIMATE_NOTE)
        r = st.columns(4)
        r[0].download_button("PDF report", pdf_bytes(sid, len(df), len(ev)), file_name=f"report_{safe}.pdf", mime="application/pdf", key="rep_pdf")
        r[1].download_button("Printable HTML", build_report(sid, df, ev), file_name=f"report_{safe}.html", mime="text/html")
        r[2].download_button("Readings CSV", df.to_csv(index=False), file_name=f"readings_{safe}.csv", key="rep_csv")
        r[3].download_button("Events CSV", ev.drop(columns=["image"], errors="ignore").to_csv(index=False), file_name=f"events_{safe}.csv")
        with st.expander("Session details"):
            opts = ["Unassigned"] + store.list_classes()
            cur = cmap.get(sid, "Unassigned")
            if cur not in opts:
                opts.append(cur)
            new = st.selectbox("Class", opts, index=opts.index(cur), key=f"cls_{sid}")
            if new != cur:
                store.set_session_class(sid, None if new == "Unassigned" else new)
                st.rerun()
        with st.expander("Delete this session"):
            ok = st.checkbox("Yes, permanently delete this session, its events and any video", key=f"ok_{sid}")
            if st.button("Delete session", disabled=not ok, icon=":material/delete:"):
                store.delete_session(sid)
                ss.pop("review_sid", None)
                st.rerun()
