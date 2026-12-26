import streamlit as st

import ui

st.set_page_config(page_title="Classroom Engagement Analyzer", page_icon="🎓", layout="wide")
ui.bootstrap()

from analytics import reports_page            # noqa: E402  (imported after set_page_config on purpose)
from home_page import home_page               # noqa: E402
from live_page import live_page               # noqa: E402
from review_page import review_page           # noqa: E402
from sessions_page import compare_page, sessions_page   # noqa: E402
import session_store as store                  # noqa: E402
from settings_page import settings_page       # noqa: E402

PAGES = {}


def _add_class():
    name = ss.get("new_class", "").strip()
    if name:
        store.add_class(name)
        ss["class_name"] = name
    ss["new_class"] = ""


def _delete_class():
    name = ss.get("del_class")
    if name:
        store.delete_class(name)
        ss["class_name"] = "All classes"


def class_switcher():
    """Brand and class switcher at the top of the sidebar (the menu sits underneath)."""
    classes = store.list_classes()
    options = ["All classes"] + classes
    if ss.get("class_name") not in options:
        ss["class_name"] = "All classes"
    with st.sidebar:
        st.markdown(f'<div class="brand"><b>◆</b>  {ui.APP_NAME}</div>', unsafe_allow_html=True)
        st.selectbox("Class", options, key="class_name")
        with st.popover("Manage classes", icon=":material/tune:", use_container_width=True):
            st.text_input("New class name", key="new_class", placeholder="e.g. Class 10B")
            st.button("Add class", on_click=_add_class, icon=":material/add:")
            if classes:
                st.selectbox("Remove a class", classes, key="del_class")
                st.button("Remove class", on_click=_delete_class, icon=":material/delete:")
                st.caption("Removing a class keeps its sessions. They become Unassigned.")


ss = st.session_state


def _home():
    home_page(PAGES)


def _sessions():
    sessions_page(PAGES)


def _review():
    review_page(PAGES)


def _compare():
    compare_page(PAGES)


PAGES["home"] = st.Page(_home, title="Home", icon=":material/home:", url_path="home", default=True)
PAGES["live"] = st.Page(live_page, title="Live", icon=":material/videocam:", url_path="live")
PAGES["sessions"] = st.Page(_sessions, title="All sessions", icon=":material/table_rows:", url_path="sessions")
PAGES["review"] = st.Page(_review, title="Review", icon=":material/timeline:", url_path="review")
PAGES["compare"] = st.Page(_compare, title="Compare", icon=":material/compare_arrows:", url_path="compare")
PAGES["reports"] = st.Page(reports_page, title="Reports", icon=":material/description:", url_path="reports")
PAGES["settings"] = st.Page(settings_page, title="Privacy and settings", icon=":material/shield:", url_path="settings")

class_switcher()
page = st.navigation({"Overview": [PAGES["home"]], "Monitor": [PAGES["live"]],
                      "Sessions": [PAGES["sessions"], PAGES["review"], PAGES["compare"]],
                      "Output": [PAGES["reports"]], "System": [PAGES["settings"]]})
if page.title != "Live":
    ui.leave_live()          # camera light off and recording finished when not on Live
page.run()
