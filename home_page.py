import streamlit as st

import ui


def home_page(pages):
    st.markdown(f"""
<div class="home">
  <div class="home-k">{ui.APP_NAME}</div>
  <div class="home-t">Understand classroom engagement,<br>responsibly.</div>
  <div class="home-s">An anonymous, AI-estimated view of how a class is responding, live and afterwards.
  No names. No face recognition. Recording is optional and off by default.</div>
</div>""", unsafe_allow_html=True)
    a, b, c, _ = st.columns([1.7, 1.7, 1.3, 3])
    if a.button("Start a session", type="primary", icon=":material/play_arrow:"):
        st.switch_page(pages["live"])
    if b.button("View sessions", icon=":material/table_rows:"):
        st.switch_page(pages["sessions"])
    if c.button("Reports", icon=":material/description:"):
        st.switch_page(pages["reports"])

    st.markdown('<div class="sec" style="margin-top:30px">What you get</div>', unsafe_allow_html=True)
    feats = [("Live", "Camera, session timer, engagement estimate, head direction, hand raises and phones, with an event stream."),
             ("Sessions and review", "Every session in one table. Open one to see a multi-track timeline, a moment-by-moment inspector, "
                                     "expression analytics and teacher notes."),
             ("Reports", "Compare sessions, break down events, and export CSV or a PDF report."),
             ("Privacy first", "Recording off by default, faces pixelated, nothing identified, and one-click deletion.")]
    for col, (t, p) in zip(st.columns(4), feats):
        col.markdown(f'<div class="priv"><h4>{t}</h4><p>{p}</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec">Privacy statement</div>', unsafe_allow_html=True)
    st.markdown("Students are never named or recognised. Only counts, percentages and events are saved. "
                "The engagement score is an estimate based on head direction, raised hands and phones. It is not a "
                "measurement of attention or learning. Video is saved only if you switch recording on, with faces "
                "pixelated by default.")
    st.caption(f"{ui.APP_NAME} is a placeholder name, not a confirmed available brand or domain.")
