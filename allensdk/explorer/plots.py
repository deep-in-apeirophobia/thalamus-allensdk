"""Time-window summaries and default activity plots."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def spike_summary(spikes, sample_ids, start, end, bin_width=0.25):
    if end <= start or bin_width <= 0:
        raise ValueError("Choose a positive time window and bin width.")
    edges = np.append(np.arange(start, end, bin_width), end)
    counts, times, rows = [], [], []
    for row, sample_id in enumerate(sample_ids):
        values = np.asarray(spikes.get(sample_id, []))
        values = values[(values >= start) & (values < end)]
        counts.append(np.histogram(values, edges)[0])
        # Bound browser payload; counts and rates still include every spike.
        displayed = values[::max(1, int(np.ceil(len(values)/2000)))][:2000]
        times.extend(displayed)
        rows.extend([str(sample_id)] * len(displayed))
    counts = np.asarray(counts).reshape(len(sample_ids), -1)
    rates = counts / np.diff(edges)
    activity = pd.Series(counts.sum(axis=1)/(end-start), index=sample_ids)
    return (edges[:-1]+edges[1:])/2, rates, activity, times, rows


def heatmap(times, values, ids, label):
    fig = go.Figure(go.Heatmap(x=times, y=[str(i) for i in ids], z=values,
                              colorscale="Viridis", colorbar_title=label))
    fig.update_layout(xaxis_title="Time (s)", yaxis_title="Sample ID", height=500)
    return fig


def population_plot(times, values, label):
    fig = go.Figure(go.Scatter(x=times, y=np.nanmean(values, axis=0), mode="lines"))
    fig.update_layout(xaxis_title="Time (s)", yaxis_title=label, height=350)
    return fig


def raster_plot(times, rows):
    fig = go.Figure(go.Scattergl(x=times, y=rows, mode="markers",
                                marker={"size": 3, "color": "#4dd8c4"}))
    fig.update_layout(xaxis_title="Time (s)", yaxis_title="Unit ID", height=500)
    return fig


def trace_plot(times, values, ids):
    fig = go.Figure()
    for sample_id, trace in zip(ids, values):
        fig.add_trace(go.Scatter(x=times, y=trace, mode="lines", name=str(sample_id)))
    fig.update_layout(xaxis_title="Time (s)", yaxis_title="ΔF/F", height=450)
    return fig
