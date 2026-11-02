"""Run with: uv run streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from explorer import data, plots
from explorer.brain import build_brain_figure, coordinate_availability, download_brain_mesh

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Allen experiment explorer", page_icon="🧠", layout="wide")
st.title("Allen experiment explorer")
st.caption("Browse recordings, select cells or units, and explore their activity.")

with st.sidebar:
    st.header("Data source")
    dataset = st.selectbox("Dataset", list(data.Dataset), format_func=lambda x: data.DATASET_LABELS[x])
    demo = dataset == data.Dataset.SYNTHETIC
    cache_dir = st.text_input("Cache directory", str(ROOT / "data" / dataset.value))
    allow_download = st.checkbox("Download missing recording files", value=False,
                                 help="A recording may be several GB. Downloads happen only when you load a recording.")
    load_catalog = st.button("Browse experiments", type="primary")
    st.caption("Samples are recorded neurons: units for Neuropixels and cells for calcium imaging.")

source_key = (dataset.value, cache_dir)
if load_catalog or (demo and st.session_state.get("catalog_key") != source_key):
    try:
        with st.spinner("Reading experiment metadata…"):
            catalog = data.load_catalog(dataset, cache_dir)
        st.session_state.update(catalog=catalog, catalog_key=source_key)
    except Exception as exc:
        st.error(f"Could not read the catalog: {exc}")

if st.session_state.get("catalog_key") != source_key:
    st.info("Choose a dataset and click Browse experiments. Metadata may download on first use.")
    st.stop()

catalog = st.session_state.catalog
st.subheader("Experiments")
query = st.text_input("Filter experiment metadata", placeholder="Session ID, brain region, genotype…")
filtered = catalog
if query:
    matches = catalog.astype(str).apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
    matches |= catalog.index.astype(str).str.contains(query, case=False, regex=False)
    filtered = catalog.loc[matches]
st.caption(f"{len(filtered):,} of {len(catalog):,} experiments")
st.dataframe(filtered, use_container_width=True, height=220)
if filtered.empty:
    st.info("No experiments match that filter.")
    st.stop()

experiment_id = st.selectbox("Experiment / session ID", filtered.index.tolist())
if st.button("Load experiment", type="primary"):
    try:
        with st.spinner("Loading recording. Large NWB files can take a while…"):
            session = data.load_session(dataset, cache_dir, int(experiment_id), allow_download=allow_download)
            samples = data.get_samples(dataset, session)
            bounds = data.time_bounds(dataset, session)
        st.session_state.update(recording=session, samples=samples, bounds=bounds,
                                recording_key=(*source_key, experiment_id))
    except Exception as exc:
        st.error(f"Could not load recording: {exc}")

if st.session_state.get("recording_key") != (*source_key, experiment_id):
    st.info("Load the selected experiment to choose samples and view activity.")
    st.stop()
session = st.session_state.recording
samples = st.session_state.samples
if demo:
    st.warning("Synthetic demo data. These spikes and coordinates are simulated, not an Allen recording.")

invalid_times = getattr(session, "invalid_times", None)
if isinstance(invalid_times, pd.DataFrame) and not invalid_times.empty:
    with st.expander("Recording quality: invalid time intervals"):
        st.caption("The recording flags these intervals as invalid. The exploratory plots include these spikes; review the intervals before interpreting rates.")
        st.dataframe(invalid_times, use_container_width=True)

st.subheader("Samples")
region_column = next((c for c in ["ecephys_structure_acronym", "structure_acronym", "targeted_structure"] if c in samples), None)
visible = samples
if region_column:
    regions = sorted(samples[region_column].dropna().astype(str).unique())
    chosen_regions = st.multiselect("Brain regions", regions)
    if chosen_regions:
        visible = samples[samples[region_column].astype(str).isin(chosen_regions)]
st.dataframe(visible.drop(columns=[c for c in ["roi_mask"] if c in visible]), use_container_width=True, height=200)
ids = st.multiselect("Samples to visualize", visible.index.tolist(), default=visible.index[:min(20, len(visible))].tolist(),
                     key=f"samples_{dataset.value}_{experiment_id}_{','.join(chosen_regions) if region_column else ''}")
if not ids:
    st.info("Select at least one sample.")
    st.stop()
if len(ids) > 200:
    st.warning("Choose at most 200 samples for interactive plots.")
    st.stop()
lo, hi = st.session_state.bounds
c1, c2, c3 = st.columns(3)
with c1:
    start = st.number_input("Start time (s)", min_value=float(lo), max_value=float(hi), value=float(lo), key=f"start_{dataset.value}_{experiment_id}")
with c2:
    end = st.number_input("End time (s)", min_value=float(lo), max_value=float(hi), value=float(min(lo+30, hi)), key=f"end_{dataset.value}_{experiment_id}")
with c3:
    bin_width = st.selectbox("Spike bin width (s)", [0.05, 0.1, 0.25, 0.5, 1.0], index=2)
if end <= start:
    st.info("End time must be after start time.")
    st.stop()
if (end-start)/bin_width > 20000:
    st.info("Use a shorter time window or a larger bin width, up to 20,000 bins.")
    st.stop()

ophys = dataset == data.Dataset.VISUAL_BEHAVIOR_OPHYS
try:
    if ophys:
        timestamps, traces = data.get_traces(dataset, session, ids)
        mask = (timestamps >= start) & (timestamps < end)
        if not mask.any():
            st.info("No imaging frames in this time window.")
            st.stop()
        times = timestamps[mask]
        values = traces.loc[ids].to_numpy()[:, mask]
        activity = pd.Series(np.nanmean(values, axis=1), index=ids)
        stride = max(1, int(np.ceil(len(times)/5000)))
        times, values = times[::stride], values[:, ::stride]
        label = "Mean ΔF/F"
    else:
        times, values, activity, raster_times, raster_rows = plots.spike_summary(
            data.get_spike_times(session, ids), ids, start, end, bin_width)
        label = "Firing rate (Hz)"
except Exception as exc:
    st.error(f"Could not read activity: {exc}")
    st.stop()

view = st.radio("Visualization", ["Activity heatmap", "Population activity", "Calcium traces" if ophys else "Spike raster", "3D brain", "Sample summary"] + (["Imaging plane"] if ophys else []), horizontal=True)
if view == "Activity heatmap":
    st.plotly_chart(plots.heatmap(times, values, ids, "ΔF/F" if ophys else label), use_container_width=True)
elif view == "Population activity":
    st.caption("Mean across the selected samples for each time bin or imaging frame.")
    st.plotly_chart(plots.population_plot(times, values, "Mean ΔF/F" if ophys else "Mean firing rate (Hz)"), use_container_width=True)
elif view == "Spike raster":
    st.plotly_chart(plots.raster_plot(raster_times, raster_rows), use_container_width=True)
    st.caption("Raster display is limited to 2,000 spikes per unit. Rates include all spikes in the selected window.")
elif view == "Calcium traces":
    st.plotly_chart(plots.trace_plot(times, values, ids), use_container_width=True)
elif view == "Imaging plane":
    projection = session.max_projection
    image = np.asarray(getattr(projection, "data", projection))
    image = image.astype(float)
    image = (image - np.nanmin(image)) / max(float(np.nanmax(image)-np.nanmin(image)), 1e-12)
    st.image(image, clamp=True, caption="Maximum intensity projection", use_column_width=True)
elif view == "3D brain":
    selected = samples.loc[ids]
    available, total = coordinate_availability(selected)
    coordinate_kind = "Synthetic coordinates" if demo else "Atlas coordinates"
    st.caption(f"{coordinate_kind} available for {available} of {total} selected samples. Color summarizes the selected time window.")
    if available:
        if demo:
            st.info("Demo positions and activity are synthetic. Their placement does not represent measured brain anatomy.")
        else:
            st.caption("Unit positions use their peak recording channels. Multiple units may share a position.")
        mesh_path = st.text_input("Allen CCF brain mesh (.obj)", str(ROOT / "data" / "atlas" / "root.obj"))
        st.caption("Optional surface: use an Allen CCF 2017 OBJ in AP, DV, LR micrometer coordinates, or download the Allen root mesh. No atlas is downloaded automatically.")
        if st.button("Download Allen brain outline"):
            try:
                with st.spinner("Downloading Allen CCF brain mesh…"):
                    download_brain_mesh(mesh_path)
            except Exception as exc:
                st.error(f"Could not download brain outline: {exc}")
        local_mesh = Path(mesh_path).expanduser() if mesh_path.strip() else None
        if local_mesh is None or not local_mesh.is_file():
            st.caption("Showing recording positions without a brain surface. Download the outline to add anatomical context.")
        try:
            st.plotly_chart(build_brain_figure(selected, activity, mesh_path=local_mesh if local_mesh and local_mesh.is_file() else None,
                                               synthetic=demo, activity_label=label), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not draw the 3D view: {exc}")
    else:
        st.info("This selection has no registered Allen CCF coordinates. Calcium imaging ROI positions are local image pixels and cannot be placed on a brain atlas.")
else:
    summary = samples.loc[ids].drop(columns=[c for c in ["roi_mask"] if c in samples]).copy()
    summary[label] = activity
    st.dataframe(summary, use_container_width=True)
    st.download_button("Download sample summary CSV", summary.to_csv().encode(), "sample_summary.csv", "text/csv")

with st.expander("Stimulus presentations"):
    try:
        stimuli = session.stimulus_presentations
        stop_col = "stop_time" if "stop_time" in stimuli else "end_time"
        st.dataframe(stimuli[(stimuli.start_time < end) & (stimuli[stop_col] >= start)], use_container_width=True)
    except (AttributeError, KeyError):
        st.caption("Stimulus timing is unavailable for this recording.")
