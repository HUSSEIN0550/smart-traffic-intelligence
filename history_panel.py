"""Controls for saved recordings, using the same layout and typography as the dashboard."""
from datetime import datetime
from html import escape
from pathlib import Path
import re
import sqlite3

import pandas as pd
import streamlit as st

from analysis_history import FILES, ORIGINAL, complete

PAGE_SIZE = 6


def timestamp(row):
    return datetime.fromisoformat(row["saved"]).strftime("%d %b %Y, %H:%M:%S")


def caption(row):
    return f"{row['name']}  /  {timestamp(row)}"


def reset_filters():
    for key, value in (("hist_query", ""), ("hist_from", None), ("hist_to", None), ("hist_page", 0)):
        st.session_state[key] = value


def change(service, action, row):
    try:
        target = st.session_state.camera_focus
        if action == "view":
            owner = next((cid for cid, entry in service.history.assignments().items()
                          if entry and entry["id"] == row["id"]), None)
            target = owner or target
        warning = service.change(action, row["id"], target)
        if action == "view":
            st.session_state.focus_after_view = target
    except ValueError as exc:
        st.error(str(exc))
        return
    except (OSError, sqlite3.Error):
        st.error("Could not change this entry. Check disk access and try again.")
        return
    message = {"delete": "Moved to Trash.", "restore": "Restored to history.",
               "view": f"Opened on {target}.", "purge": "Permanently deleted."}[action]
    clear_confirmation()
    st.session_state.hist_notice = (warning, message)
    st.rerun()


def clear_confirmation():
    st.session_state.pop("hist_pending", None)


@st.dialog("Delete analysis", on_dismiss=clear_confirmation)
def confirm_removal(service, row, permanent, current):
    st.text(caption(row))
    if permanent:
        st.warning("Permanently delete this uploaded copy, the processed video and its reports? "
                   "This cannot be undone.")
    else:
        st.write("Move this analysis to Trash? Its files will stay on disk until permanently deleted.")
        if current:
            st.caption(f"{current} will have no recording until another is assigned.")
    left, right = st.columns(2)
    if left.button("Cancel", key="hist_cancel", width="stretch"):
        clear_confirmation()
        st.rerun()
    label = "Delete permanently" if permanent else "Move to Trash"
    if right.button(label, type="primary", key="confirm_" + row["id"], width="stretch"):
        change(service, "purge" if permanent else "delete", row)


@st.dialog("Download results")
def download_files(history, row):
    st.text(caption(row))
    try:
        history.get(row["id"])
        folder = history.path(row["id"])
    except ValueError as exc:
        st.error(str(exc))
        return
    stem = re.sub(r"[^\w.-]+", "_", Path(row["name"]).stem, flags=re.UNICODE)[:72] or "traffic"
    stem += "_" + row["id"][:8]
    for key, title, suffix, mime in (
        ("video", "Processed video (MP4)", "_processed.mp4", "video/mp4"),
        ("traffic", "Traffic data (CSV)", "_traffic.csv", "text/csv"),
        ("crossings", "Crossing details (CSV)", "_crossings.csv", "text/csv"),
    ):
        path = folder / FILES[key]
        if path.is_file():
            st.download_button(title, path.read_bytes, stem + suffix, mime,
                               key=f"history_{key}_{row['id']}", on_click="ignore", width="stretch")
        else:
            st.caption(f"{title} unavailable.")


def comparison(first, second):
    rows = []
    for title, field, digits in (
        ("Duration (s)", "duration", 3), ("Vehicles", "vehicles", 0),
        ("Flow (veh/min)", "flow", 2), ("Cars", "cars", 0), ("Trucks", "trucks", 0),
        ("Buses", "buses", 0), ("Motorcycles", "motorcycles", 0),
        ("Final congestion", "congestion", None), ("Final score / 100", "score", 2),
        ("Counting line (%)", "percent", 1),
    ):
        a, b = first[field], second[field]
        if digits is None or a is None or b is None:
            rows.append([title, str(a) if a is not None else "N/A", str(b) if b is not None else "N/A", "—"])
        else:
            delta = b - a
            rows.append([title, f"{a:.{digits}f}", f"{b:.{digits}f}",
                         f"{delta:+.{digits}f}" if delta else "0"])
    return pd.DataFrame(rows, columns=["Metric", "A", "B", "B − A"])


@st.dialog("Compare analyses", width="large")
def compare(history, first):
    options = {r["id"]: r for r in history.search() if r["id"] != first["id"]}
    if not options:
        st.info("Save another analysis to compare recordings.")
        return
    st.text("A   " + caption(first))
    key = st.selectbox("B   Compare with", list(options), key="compare_" + first["id"],
                       format_func=lambda k: caption(options[k]))
    second = options[key]
    st.table(comparison(first, second), hide_index=True)
    st.caption("For clips of different lengths, compare vehicles per minute. "
               "Congestion and score refer to the final frame.")


def history_panel(service, active_id, busy, assignments):
    owners = {item["id"]: cid for cid, item in assignments.items() if item}
    history = service.history
    heading, mode = st.columns([3, 1], vertical_alignment="center")
    heading.subheader("Analysis history")
    trash = mode.toggle("Show trash", key="hist_trash", on_change=reset_filters)
    notice = st.session_state.pop("hist_notice", None)
    if notice:
        warning, message = notice
        if warning:
            st.warning(warning)
        else:
            st.success(message)
    if not trash:
        st.caption(f"View opens the linked camera. Unassigned recordings open on {st.session_state.camera_focus}.")
    if busy:
        st.caption("Viewing and deleting saved results will be available when processing ends.")
    search, dates, clear = st.columns([2.4, 2.45, .62], vertical_alignment="bottom")
    date1, date2 = dates.columns(2, wrap=False)
    text = search.text_input("Search videos", key="hist_query", placeholder="Video name")
    start = date1.date_input("From", value=None, key="hist_from", format="DD/MM/YYYY")
    end = date2.date_input("To", value=None, key="hist_to", format="DD/MM/YYYY")
    clear.button("Reset", on_click=reset_filters, key="hist_reset", width="stretch")
    if start and end and start > end:
        st.warning("Choose an end date on or after the start date.")
        return
    signature = (text, start, end, trash)
    if st.session_state.get("hist_signature") != signature:
        st.session_state.hist_page = 0
        st.session_state.hist_signature = signature
    items = history.search(text, start, end, trash)
    if not items:
        st.caption("No matching analyses." if text or start or end else
                   ("Trash is empty." if trash else "No saved analyses yet."))
        return
    total_pages = (len(items) + PAGE_SIZE - 1) // PAGE_SIZE
    page = min(max(0, st.session_state.get("hist_page", 0)), total_pages - 1)
    st.session_state.hist_page = page
    note = "Files remain on disk until permanently deleted." if trash else (
        "Saved on this device. Congestion refers to the final frame.")
    st.caption(f"{len(items)} {'recording' if len(items) == 1 else 'recordings'}  /  {note}")
    for row in items[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]:
        key = row["id"]
        current = key == active_id
        original = key == ORIGINAL
        label = "Original" if original else ""
        if key in owners:
            label = (label + "  /  " if label else "") + owners[key]
            if current:
                label += "  /  In use"
        elif row.get("recorded_for"):
            label = (label + "  /  " if label else "") + "Saved for " + row["recorded_for"]
        with st.container(border=True):
            info, actions = st.columns([1.17, 1], vertical_alignment="center")
            with info:
                st.html('<div style="overflow-wrap:anywhere"><strong>' + escape(row["name"]) +
                        '</strong> <small>' + escape(label) + '</small></div>')
                unit = "vehicle" if row["vehicles"] == 1 else "vehicles"
                st.caption(f"{timestamp(row)}  /  {row['duration']:.2f} s  /  "
                           f"{row['vehicles']} {unit}  /  {row['congestion']}")
            with actions.container(horizontal=True, gap="small"):
                if trash:
                    if st.button("Restore", key="restore_" + key, disabled=busy):
                        change(service, "restore", row)
                    if st.button("Delete permanently", key="purge_" + key, disabled=busy):
                        st.session_state.hist_pending = (key, True)
                else:
                    if st.button("View", key="open_" + key, disabled=busy or current):
                        change(service, "view", row)
                    if st.button("Download", key="download_" + key):
                        download_files(history, row)
                    if st.button("Compare", key="compare_btn_" + key):
                        compare(history, row)
                    if st.button("Delete", key="delete_" + key, disabled=busy or original,
                                 help="The original recording is protected." if original else None):
                        st.session_state.hist_pending = (key, False)
            if not trash and not complete(history.path(key)):
                st.caption("Some saved files are missing. Available downloads are still accessible.")
    pending = st.session_state.get("hist_pending")
    if pending:
        pending_id, permanent = pending
        target = next((item for item in items if item["id"] == pending_id), None)
        if target and permanent == trash and not busy:
            confirm_removal(service, target, permanent, owners.get(pending_id))
        else:
            clear_confirmation()
    if total_pages > 1:
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("Previous", disabled=page == 0, key="hist_prev"):
                st.session_state.hist_page = page - 1
                st.rerun()
            st.caption(f"Page {page + 1} of {total_pages}")
            if st.button("Next", disabled=page + 1 == total_pages, key="hist_next"):
                st.session_state.hist_page = page + 1
                st.rerun()
