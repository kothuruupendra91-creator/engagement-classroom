import altair as alt
import pandas as pd
import streamlit as st

import session_store as store
import ui
from ui import ESTIMATE_NOTE

ss = st.session_state


def _filtered():
    """Sessions table for the class chosen in the sidebar."""
    tbl, rd, ev = store.summary()
    if tbl.empty:
        return tbl, rd, ev
    cls = ss.get("class_name", "All classes")
    if cls != "All classes":
        tbl = tbl[tbl["Class"] == cls].reset_index(drop=True)
    return tbl, rd, ev


def sessions_page(pages):
    ui.hero("All sessions", "Select one row to open its review, or two or more to compare them")
    tbl, rd, ev = _filtered()
    if tbl.empty:
        st.markdown(ui.idle_card("No sessions for this class yet. Start one on the Live page."), unsafe_allow_html=True)
        return
    st.caption(ESTIMATE_NOTE)
    k = st.columns(4)
    k[0].metric("Sessions", len(tbl))
    k[1].metric("Average engagement", f"{tbl['Engagement'].mean():.0f}%")
    best = tbl.loc[tbl["Engagement"].idxmax()]
    k[2].metric(f"Best session ({best['Date'][:6]})", f"{best['Engagement']:.0f}%")
    k[3].metric("Hand raises / phones", f"{tbl['Hands'].sum()} / {tbl['Phones'].sum()}")

    q = st.text_input("Search", placeholder="Search by date, class or note text", label_visibility="collapsed")
    if q.strip():
        notes = ev[(ev["event_type"] == "teacher_note") & ev["detail"].str.contains(q, case=False, na=False)]
        hit = (tbl["Date"].str.contains(q, case=False) | tbl["Class"].str.contains(q, case=False)
               | tbl["session_id"].isin(set(notes["session_id"])))
        tbl = tbl[hit].reset_index(drop=True)
        if tbl.empty:
            st.info("No sessions match your search.")
            return

    st.markdown('<div class="sec">Sessions</div>', unsafe_allow_html=True)
    cfg = {"Engagement": st.column_config.ProgressColumn("Engagement", format="%.0f%%", min_value=0, max_value=100),
           "Trend": st.column_config.LineChartColumn("Trend", y_min=0, y_max=100),
           "Students": st.column_config.NumberColumn("Students", width="small"),
           "Hands": st.column_config.NumberColumn("Hands", width="small"),
           "Phones": st.column_config.NumberColumn("Phones", width="small"),
           "Events": st.column_config.NumberColumn("Events", width="small")}
    sel = st.dataframe(tbl, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="multi-row",
                       key="sessions_table", column_config=cfg,
                       column_order=["Date", "Class", "Duration", "Students", "Engagement", "Trend", "Hands", "Phones", "Events"])
    rows = list(sel.selection.rows)
    rows = [r for r in rows if r < len(tbl)]

    b = st.columns([1.5, 2, 4])
    if b[0].button("Open review", type="primary", disabled=len(rows) != 1, icon=":material/timeline:"):
        ss["review_sid"] = tbl.iloc[rows[0]]["session_id"]
        st.switch_page(pages["review"])
    if b[1].button(f"Compare selected ({len(rows)})", disabled=len(rows) < 2, icon=":material/compare_arrows:"):
        ss["compare_ids"] = list(tbl.iloc[rows]["session_id"])
        st.switch_page(pages["compare"])
    if not rows:
        b[2].caption("Click the box at the left of a row to select it.")


def compare_page(pages):
    ui.hero("Compare", "Put sessions side by side: engagement over time, lows and highs, hands and phones")
    tbl, rd, ev = _filtered()
    if tbl.empty:
        st.markdown(ui.idle_card("No sessions to compare yet."), unsafe_allow_html=True)
        return
    label = {r.session_id: f"{r.Date} · {r.Class}" for r in tbl.itertuples()}
    default = [s for s in ss.get("compare_ids", []) if s in label] or list(tbl["session_id"][:2])
    chosen = st.multiselect("Sessions to compare", list(label), default=default, format_func=label.get)
    if len(chosen) < 2:
        st.info("Choose at least two sessions.")
        return
    sub = tbl[tbl["session_id"].isin(chosen)].copy()
    sub["Label"] = sub["session_id"].map(label)
    d = rd[rd["session_id"].isin(chosen)].copy()
    d["Minutes"] = d.groupby("session_id")["ts"].transform(lambda s: (s - s.min()).dt.total_seconds() / 60)
    d["Session"] = d["session_id"].map(label)

    st.markdown('<div class="sec">Engagement over time</div>', unsafe_allow_html=True)
    st.altair_chart(alt.Chart(d).mark_line(strokeWidth=2.5, interpolate="monotone").encode(
        x=alt.X("Minutes:Q", title="Minutes into session"),
        y=alt.Y("class_pct:Q", title="Engagement %", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Session:N", legend=alt.Legend(orient="bottom", title=None),
                        scale=alt.Scale(range=["#FFD84D", "#F472B6", "#C4B5FD", "#FDBA74", "#6EE7A8", "#7DD3FC"])),
        tooltip=["Session", alt.Tooltip("Minutes:Q", format=".1f"), alt.Tooltip("class_pct:Q", format=".0f")]
    ).properties(height=320), use_container_width=True)

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="sec">Average, lowest and highest</div>', unsafe_allow_html=True)
        m = sub.melt(id_vars="Label", value_vars=["Engagement", "Lowest", "Highest"], var_name="Measure", value_name="Percent")
        st.altair_chart(alt.Chart(m).mark_bar().encode(
            x=alt.X("Label:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
            xOffset="Measure:N", y=alt.Y("Percent:Q", scale=alt.Scale(domain=[0, 100]), title="%"),
            color=alt.Color("Measure:N", scale=alt.Scale(domain=["Engagement", "Lowest", "Highest"],
                                                          range=["#FFD84D", "#FF7B7B", "#6EE7A8"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Label", "Measure", alt.Tooltip("Percent:Q", format=".0f")]).properties(height=260),
            use_container_width=True)
    with b:
        st.markdown('<div class="sec">Participation and phones</div>', unsafe_allow_html=True)
        mins = sub["Duration"].map(lambda t: max(int(t[:2]) + int(t[3:]) / 60, 0.1))
        sub["Hand raises per 10 min"] = (sub["Hands"] / mins * 10).round(1)
        sub["Phone detections per 10 min"] = (sub["Phones"] / mins * 10).round(1)
        m2 = sub.melt(id_vars="Label", value_vars=["Hand raises per 10 min", "Phone detections per 10 min"],
                      var_name="Measure", value_name="Rate")
        st.altair_chart(alt.Chart(m2).mark_bar().encode(
            x=alt.X("Label:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)), xOffset="Measure:N",
            y=alt.Y("Rate:Q", title="Per 10 minutes"),
            color=alt.Color("Measure:N", scale=alt.Scale(range=["#C4B5FD", "#F472B6"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Label", "Measure", "Rate"]).properties(height=260), use_container_width=True)

    st.markdown('<div class="sec">Side by side</div>', unsafe_allow_html=True)
    first = sub["Engagement"].iloc[0]
    sub["Change vs first"] = (sub["Engagement"] - first).round(1)
    st.dataframe(sub[["Date", "Class", "Duration", "Students", "Engagement", "Change vs first", "Lowest", "Highest",
                      "Hands", "Phones", "Events"]], hide_index=True, use_container_width=True)
    st.caption(ESTIMATE_NOTE)
