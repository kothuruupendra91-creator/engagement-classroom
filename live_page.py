import os
import time

import cv2
import streamlit as st

import config
import database as db
import pandas as pd

import session_store as store
import ui
from live_processor import LiveProcessor
from ui import ESTIMATE_NOTE, ACCENT, BAD, GOOD, MUTED, WARN, chip, mmss

ss = st.session_state


def open_camera(holder, index):
    cap = holder["cap"]
    if cap is not None and (holder.get("index") != index or not cap.isOpened()):
        cap.release()
        cap = None
    if cap is None:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)   # DSHOW = Windows
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        holder["cap"], holder["index"] = cap, index
    return cap


def get_proc():
    """One LiveProcessor (and its own detector state) per visitor session."""
    if "proc" not in ss:
        from analyzer import Analyzer
        ss.proc = LiveProcessor(Analyzer(config.MAX_STUDENTS), ui.get_recorder(), ui.get_slots(), ss.token)
    return ss.proc


def rtc_config():
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    if os.environ.get("TURN_URL"):                  # optional relay server for strict networks
        servers.append({"urls": [os.environ["TURN_URL"]], "username": os.environ.get("TURN_USER", ""),
                        "credential": os.environ.get("TURN_PASS", "")})
    return {"iceServers": servers}


def status_chips(cam_on, rec_on, blur, fps, elapsed=0, n=None):
    h = chip("CAMERA ON", ACCENT) if cam_on else chip("CAMERA OFF", "#6F9285", "○")
    cls = ss.get("class_name", "All classes")
    if cam_on:
        h += chip(("CLASS " + cls.upper()) if cls != "All classes" else "NO CLASS SET", ACCENT if cls != "All classes" else WARN, "")
        h += chip(mmss(elapsed), MUTED, "")
        h += chip(f"{n} STUDENT{'S' if n != 1 else ''}", GOOD) if n else chip("NO FACES FOUND", WARN)
        h += chip(f"{fps:.0f} FPS", MUTED, "")
        if fps > 0:
            h += chip(f"{1000 / fps:.0f} ms / frame", MUTED, "")
    if rec_on:
        h += chip("REC · faces pixelated" if blur else "REC · faces visible", BAD)
    return h + chip("AI-estimated · anonymous", MUTED, "ⓘ")


def mini_timeline_html(sid, minutes=15):
    """Last 15 minutes as one strip: engagement line, hand raises, phones, drops and questions."""
    rd, ev = db.read_session(sid), db.read_events(sid)
    if rd.empty:
        return '<div class="note">The timeline fills in as the session runs.</div>'
    rd["ts"], ev["ts"] = pd.to_datetime(rd["ts"]), pd.to_datetime(ev["ts"])
    end = rd["ts"].max()
    start = end - pd.Timedelta(minutes=minutes)
    rd, ev = rd[rd["ts"] >= start], ev[ev["ts"] >= start]
    W, H = 600, 50
    span = max((end - start).total_seconds(), 1)
    X = lambda t: (t - start).total_seconds() / span * W
    line = " ".join(f"{X(t):.1f},{H - 16 - p / 100 * (H - 26):.1f}" for t, p in zip(rd["ts"], rd["class_pct"]))
    out = [f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none" style="width:100%;height:{H}px;background:#12302A;'
           f'border:1px solid #234A40;border-radius:8px"><polyline fill="none" stroke="{ACCENT}" stroke-width="2" points="{line}"/>']
    for r in store.phone_intervals(ev, end).itertuples():
        out.append(f'<rect x="{X(r.start):.1f}" y="{H - 10}" width="{max(X(r.end) - X(r.start), 3):.1f}" height="5" rx="2" fill="#F472B6"/>')
    colour = {"hand_raised": "#C4B5FD", "engagement_drop": BAD, "question_asked": "#7DD3FC"}
    for r in ev.itertuples():
        if r.event_type == "hand_raised":
            out.append(f'<circle cx="{X(r.ts):.1f}" cy="7" r="3.5" fill="{colour[r.event_type]}"/>')
        elif r.event_type in ("engagement_drop", "question_asked"):
            out.append(f'<line x1="{X(r.ts):.1f}" x2="{X(r.ts):.1f}" y1="2" y2="{H - 2}" stroke="{colour[r.event_type]}" stroke-width="1.5" opacity=".7"/>')
    return "".join(out) + '</svg><div class="note">Last 15 minutes: engagement line, hand raises (violet), phones (amber), drops (red), questions (blue)</div>'


def feed(sid):
    return ui.feed_html(db.read_events(sid), limit=8)


def panel_html(snap):
    c = snap["counts"]
    if c is None:
        dash = [(l, "-", col) for l, col in (("Engaged", GOOD), ("Partial", WARN), ("Disengaged", BAD),
                                             ("Hands raised", "#C4B5FD"), ("Phones", "#F472B6"), ("Students", "#7DD3FC"))]
        return ui.big_kpi("Class engagement (AI estimate)", "--", MUTED) + ui.tile_grid(dash)
    trend, delta, dcol = snap["trend"], "", MUTED
    if len(trend) > 1:
        d = trend[-1] - trend[max(0, len(trend) - 60)]
        delta, dcol = f"{d:+.0f} / 60s", GOOD if d >= 0 else BAD
    top = max(c["emotions"], key=c["emotions"].get) if c["emotions"] else None
    tiles = [("Engaged", c["engaged"], GOOD), ("Partial", c["partial"], WARN), ("Disengaged", c["disengaged"], BAD),
             ("Hands raised", c["hands"], "#C4B5FD"), ("Phones", c["phones"], "#F472B6"),
             ("Students", c["total"], "#7DD3FC"), ("Facing board", f'{c["facing"]}/{c["total"]}', ACCENT),
             ("Expression", top.capitalize() if top else "n/a", MUTED), ("Recording", "ON" if snap["rec"] else "OFF", MUTED)]
    return (ui.big_kpi("Class engagement (AI estimate)", f'{snap["pct"]:.0f}%', ui.pct_colour(snap["pct"]),
                       delta, dcol, trend[-90:]) + ui.tile_grid(tiles))


def draw_stats(w, snap, blur):
    c = snap["counts"]
    w["chips"].markdown(status_chips(True, snap["rec"], blur, snap["fps"], snap["elapsed"], c["total"] if c else 0),
                        unsafe_allow_html=True)
    w["panel"].markdown(panel_html(snap), unsafe_allow_html=True)
    if snap["phone_error"]:
        w["note"].caption("Phone detection unavailable: " + snap["phone_error"][:90])


def live_page():
    S = ss.settings
    browser = S["camera_source"] == "browser"
    ui.hero("Live", "Start a session: the camera opens and detection begins automatically")
    chips_ph = st.empty()
    holder = ui.get_camera_holder()

    a = st.columns([1.3, 1.6, 1.2, 1.1, 1.1])
    if not ss.running:
        if a[0].button("Start session", type="primary", icon=":material/play_arrow:"):
            if not ui.acquire_slot(ss.token):
                st.error("The server is busy with other live sessions. Please try again in a minute.")
            else:
                ss.session_id, ss.running = ui.new_session_id(), True
                get_proc().start_session(ss.session_id)
                cls = ss.get("class_name", "All classes")
                store.set_session_class(ss.session_id, None if cls == "All classes" else cls)
    elif a[0].button("End session", icon=":material/stop:"):
        ss.running = False
        get_proc().end_session()
        ui.release_camera(holder)
        st.rerun()
    if a[1].button(f"Ask a question ({config.QUESTION_WINDOW_SEC}s)", disabled=not ss.running, icon=":material/quiz:"):
        get_proc().ask_question()
    if a[2].button("Calibrate", disabled=not ss.running, icon=":material/center_focus_strong:"):
        get_proc().request_calibration()
    rec_on = False
    if browser:
        a[3].caption("Recording: local only")
    else:
        rec_on = a[3].toggle("Record", value=S["record_default"], key="rec_on", disabled=not ss.running) and ss.running
    with a[4].popover("Features", icon=":material/tune:", use_container_width=True):
        use_pose = st.checkbox("Hand raise + hidden-face detection", True)
        use_phone = st.checkbox("Phone detection", True)
        show_debug = st.checkbox("Show debug numbers", False)
        st.caption("Sensitivity, camera and privacy options are under Privacy and settings.")
    st.caption(f"Session {ss.session_id}" if ss.running else "No session running")
    thr = {k: S[k] for k in ("yaw_ok", "yaw_away", "pitch_ok", "pitch_away")}
    config.PHONE_CONF = S["phone_conf"]

    left, right = st.columns([5, 3], gap="large")
    w = {"chips": chips_ph}
    with right:
        w["panel"] = st.empty()
        w["note"] = st.empty()
        st.caption(ESTIMATE_NOTE)

    if not ss.running:
        chips_ph.markdown(status_chips(False, False, True, 0), unsafe_allow_html=True)
        w["panel"].markdown(panel_html({"counts": None}), unsafe_allow_html=True)
        with left:
            st.markdown(ui.idle_card("Camera is off. Press Start session to begin monitoring."), unsafe_allow_html=True)
            st.markdown('<div class="sec">Event stream</div>', unsafe_allow_html=True)
            st.markdown(feed(ss.session_id), unsafe_allow_html=True)
        ui.release_camera(holder)
        return

    proc = get_proc()
    proc.configure(thr, use_pose, use_phone, show_debug, rec_on, S["pixelate"])
    ctx = video_ph = None
    with left:
        if browser:
            try:
                import av
                from streamlit_webrtc import WebRtcMode, webrtc_streamer
            except ImportError:
                st.error("Browser camera needs:  pip install streamlit-webrtc")
                return

            def on_frame(frame, _proc=proc):
                return av.VideoFrame.from_ndarray(_proc.process(frame.to_ndarray(format="bgr24")), format="bgr24")

            ctx = webrtc_streamer(key="engagement-cam", mode=WebRtcMode.SENDRECV, rtc_configuration=rtc_config(),
                                  media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
                                  video_frame_callback=on_frame, async_processing=True, desired_playing_state=True)
        else:
            video_ph = st.empty()
        st.markdown('<div class="sec">Timeline</div>', unsafe_allow_html=True)
        strip_ph = st.empty()
        st.markdown('<div class="sec">Event stream</div>', unsafe_allow_html=True)
        feed_ph = st.empty()
    feed_ph.markdown(feed(ss.session_id), unsafe_allow_html=True)
    strip_ph.markdown(mini_timeline_html(ss.session_id), unsafe_allow_html=True)

    if browser:
        chips_ph.markdown(status_chips(False, False, True, 0), unsafe_allow_html=True)
        if not ctx.state.playing:
            left.caption("Allow camera access in your browser when asked. Detection starts as soon as it plays.")
        n = 0
        while ctx.state.playing:
            draw_stats(w, proc.snapshot(), S["pixelate"])
            n += 1
            if n % 4 == 0:
                feed_ph.markdown(feed(ss.session_id), unsafe_allow_html=True)
                strip_ph.markdown(mini_timeline_html(ss.session_id), unsafe_allow_html=True)
            time.sleep(0.25)
        return

    cap = open_camera(holder, S["camera_index"])
    if not cap.isOpened():
        st.error("Cannot open the camera. Close other apps using it, or pick another camera in Privacy and settings.")
        return
    n = 0
    while ss.get("running", False):
        ok, frame = cap.read()
        if not ok:
            st.error("Camera read failed.")
            break
        try:
            out = proc.process(frame)
        except Exception as e:
            st.error(f"Processing error: {e}")
            break
        video_ph.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        if proc.rec_error:
            st.warning("Could not start the video recorder.")
            proc.rec_error = False
        n += 1
        if n % 5 == 0:
            draw_stats(w, proc.snapshot(), S["pixelate"])
        if n % 10 == 0:
            feed_ph.markdown(feed(ss.session_id), unsafe_allow_html=True)
            strip_ph.markdown(mini_timeline_html(ss.session_id), unsafe_allow_html=True)
        time.sleep(0.01)
