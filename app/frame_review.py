"""Review flagged frames of the preprocessed cache: accept or reject each one.

Run from the repository root (VS Code forwards the port to your browser):

    streamlit run app/frame_review.py

Decisions are saved immediately to the review file named in
configs/preprocess.yaml (qc.review_file). Apply them to the cache with

    python scripts/preprocess_scss_net.py --apply-review

Set SOLARSIGHT_PREPROCESS_CONFIG to use another preprocessing config.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from solarsight.config import PreprocessConfig, load_config
from solarsight.data.dataset import CacheReader
from solarsight.preprocessing import qc
from solarsight.preprocessing.review import (
    clear_decision,
    load_reviews,
    record_decision,
    review_queue,
)
from solarsight.visualization.overlays import draw_label_outlines

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("SOLARSIGHT_PREPROCESS_CONFIG", REPO / "configs/preprocess.yaml"))
MAIN_SIZE, THUMB_SIZE = 512, 200

st.set_page_config(page_title="SolarSight frame review", layout="wide")
os.chdir(REPO)  # config paths are relative to the repository root


@st.cache_resource
def open_cache(cache_dir: str) -> tuple[CacheReader, pd.DataFrame]:
    reader = CacheReader(cache_dir)
    frames = pd.read_parquet(Path(cache_dir) / "frames.parquet")
    return reader, frames


def to_display(values: np.ndarray, size: int, normalised: bool) -> np.ndarray:
    """uint8 image for st.image: z-scores shown over [-3, 3], bytes as they are."""
    if normalised:
        values = np.clip((values + 3.0) / 6.0 * 255.0, 0, 255)
    image = cv2.resize(values.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return image.astype(np.uint8)


def frame_image(
    reader: CacheReader, row: pd.Series, size: int, normalised: bool, overlay: bool = False
) -> np.ndarray:
    raw = np.asarray(reader.images[int(row["sample_index"]), int(row["channel_index"])])
    if normalised:
        lut = reader.lut(int(row["wavelength"]), float(row["lvl_num"]), float(row["disk_median"]))
        image = to_display(lut[raw], size, True)
    else:
        image = to_display(raw, size, False)
    if overlay:
        sample_id = reader.samples.iloc[int(row["sample_index"])]["sample_id"]
        image = draw_label_outlines(image, reader.labels.get(sample_id, {}))
    return image


def caption(row: pd.Series) -> str:
    return f"{row['wavelength']} Å  {row['date_obs']:%Y-%m-%d %H:%M}  (L{row['lvl_num']:.1f})"


config = load_config(CONFIG_PATH, PreprocessConfig)
cache_dir = config.paths.output_root / config.name
if config.qc.review_file is None:
    st.error(f"Set qc.review_file in {CONFIG_PATH} to store review decisions.")
    st.stop()
if not (cache_dir / "frames.parquet").exists():
    st.error(f"No cache at {cache_dir}. Run scripts/preprocess_scss_net.py first.")
    st.stop()

reader, frames = open_cache(str(cache_dir))
review_path = config.qc.review_file
reviews = load_reviews(review_path)
queue = review_queue(frames)

# --- sidebar: filters and progress ---------------------------------------------------

st.sidebar.title("Frame review")
st.sidebar.caption(f"Cache `{cache_dir}`\n\nDecisions → `{review_path}`")
all_flags = sorted({f for flags in queue["flags"] for f in flags.split(";") if f})
flag_filter = st.sidebar.multiselect(
    "Flags", all_flags, default=all_flags, format_func=lambda f: f"{f} ({qc.describe_flag(f)})"
)
channels = sorted(queue["wavelength"].unique().tolist())
channel_filter = st.sidebar.multiselect("Channels (Å)", channels, default=channels)
status = st.sidebar.radio("Show", ["Undecided", "All", "Rejected", "Accepted"], horizontal=True)
normalised = st.sidebar.toggle("Show normalised values (z-score)", value=True)
overlay = st.sidebar.toggle("Show label outlines (CH cyan, AR magenta)", value=True)
labelled_frames = set(
    pd.read_parquet(cache_dir / "label_qc.parquet", columns=["annotated_frame"])[
        "annotated_frame"
    ]
)

decided = queue["frame"].map(lambda f: f in reviews.frames)
st.sidebar.progress(
    float(decided.mean()) if len(queue) else 1.0,
    text=f"{int(decided.sum())} of {len(queue)} flagged frames reviewed",
)
counts = pd.Series([r.decision for r in reviews.frames.values()]).value_counts()
st.sidebar.write(
    f"Accepted {int(counts.get('accept', 0))} · Rejected {int(counts.get('reject', 0))}"
)
automatic = frames[(frames["excluded"] != "") & ~frames["frame"].isin(queue["frame"])]
with st.sidebar.expander(f"Excluded automatically ({len(automatic)}), not reviewable"):
    for row in automatic.itertuples():
        st.caption(f"{row.wavelength} Å {row.date_obs:%Y-%m-%d}: {row.excluded}")
st.sidebar.info(
    "Apply decisions to the cache:\n\n`python scripts/preprocess_scss_net.py --apply-review`"
)

selected = queue[
    queue["flags"].map(lambda f: any(x in flag_filter for x in f.split(";")))
    & queue["wavelength"].isin(channel_filter)
]
decision_of = selected["frame"].map(
    lambda f: reviews.frames[f].decision if f in reviews.frames else None
)
if status == "Undecided":
    selected = selected[decision_of.isna()]
elif status == "Rejected":
    selected = selected[decision_of == "reject"]
elif status == "Accepted":
    selected = selected[decision_of == "accept"]

if selected.empty:
    st.success("Nothing left to review with these filters.")
    st.stop()

# --- current frame ------------------------------------------------------------------

pos = min(st.session_state.get("pos", 0), len(selected) - 1)
row = selected.iloc[pos]
frame = row["frame"]

nav = st.columns([1, 1, 6])
if nav[0].button("◀ Previous", disabled=pos == 0, use_container_width=True):
    st.session_state.pos = pos - 1
    st.rerun()
if nav[1].button("Next ▶", disabled=pos >= len(selected) - 1, use_container_width=True):
    st.session_state.pos = pos + 1
    st.rerun()
nav[2].markdown(f"**{pos + 1} / {len(selected)}** · `{frame}`")

flags = [f for f in row["flags"].split(";") if f]
st.subheader(caption(row))
if frame in labelled_frames:
    st.warning(
        "**Labelled frame**: a label was drawn on this exact frame. Rejecting it also "
        "discards that label; reject only if the image is genuinely unusable."
    )
st.markdown("\n".join(f"- **{f}**: {qc.describe_flag(f)}" for f in flags))
metrics = st.columns(5)
metrics[0].metric("Disk median (byte)", f"{row['disk_median']:.1f}")
metrics[1].metric("Inversion ratio", "n/a" if pd.isna(row["inversion_ratio"])
                  else f"{row['inversion_ratio']:.3f}")
metrics[2].metric("Disk saturated", f"{row['disk_frac_255']:.2%}")
metrics[3].metric("Disk at dark limit", f"{row['disk_frac_floor']:.2%}")
metrics[4].metric("MISSVALS", "n/a" if pd.isna(row["missvals"]) else int(row["missvals"]))

# The flagged frame between the same channel's previous and next frames.
same_channel = frames[frames["wavelength"] == row["wavelength"]].sort_values("date_obs")
k = int(np.flatnonzero(same_channel["frame"].to_numpy() == frame)[0])
panels = st.columns(3)
for column, offset, label in ((panels[0], -1, "previous"), (panels[1], 0, "flagged"),
                              (panels[2], 1, "next")):
    if 0 <= k + offset < len(same_channel):
        other = same_channel.iloc[k + offset]
        size = MAIN_SIZE if offset == 0 else MAIN_SIZE // 2 + 96
        column.image(frame_image(reader, other, size, normalised, overlay),
                     caption=f"{label}: {caption(other)}")
    else:
        column.caption(f"no {label} frame")

# The other channels of the same sample.
st.markdown("**Same sample, other channels**")
siblings = frames[(frames["sample_index"] == row["sample_index"]) & (frames["frame"] != frame)]
thumbs = st.columns(max(len(siblings), 1))
for column, (_, other) in zip(thumbs, siblings.sort_values("wavelength").iterrows()):
    column.image(frame_image(reader, other, THUMB_SIZE, normalised, overlay),
                 caption=caption(other))

# --- decision ---------------------------------------------------------------------

current = reviews.frames.get(frame)
if current:
    st.info(f"Current decision: **{current.decision}**"
            + (f" — {current.note}" if current.note else "")
            + f" ({current.reviewed_at:%Y-%m-%d %H:%M} UTC)")
note = st.text_input("Note (optional)", value=current.note if current else "", key=f"note-{frame}")
buttons = st.columns([1, 1, 1, 5])


def decide(decision: str | None) -> None:
    if decision is None:
        clear_decision(review_path, frame)
    else:
        record_decision(review_path, frame, decision, note=note, flags=row["flags"])
    # In "Undecided" view the decided frame drops out, so the next one slides into place.
    if status != "Undecided":
        st.session_state.pos = min(pos + 1, len(selected) - 1)


if buttons[0].button("✅ Accept (keep)", type="primary", use_container_width=True):
    decide("accept")
    st.rerun()
if buttons[1].button("❌ Reject (exclude)", use_container_width=True):
    decide("reject")
    st.rerun()
if buttons[2].button("Clear decision", disabled=current is None, use_container_width=True):
    decide(None)
    st.rerun()
