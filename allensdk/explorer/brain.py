"""Activity at measured Allen CCF positions, with an optional atlas OBJ mesh.

Allen CCF mesh axes are AP, DV, LR in micrometers. Recording positions are
peak-channel estimates, not reconstructed neuron locations. No network access
occurs unless ``download_brain_mesh`` is explicitly called.
"""

from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go


CCF_COLUMNS = (
    "anterior_posterior_ccf_coordinate",
    "dorsal_ventral_ccf_coordinate",
    "left_right_ccf_coordinate",
)
MESH_URL = (
    "https://download.alleninstitute.org/informatics-archive/current-release/"
    "mouse_ccf/annotation/ccf_2017/structure_meshes/997.obj"
)


def join_peak_channel_coordinates(units: pd.DataFrame, channels: pd.DataFrame) -> pd.DataFrame:
    """Fill missing unit coordinates using the recorded peak channel ID."""
    result = units.copy()
    channel_key = "peak_channel_id" if "peak_channel_id" in result else "ecephys_channel_id"
    if channel_key not in result:
        return result
    if not channels.index.is_unique:
        raise ValueError("Channel IDs must be unique to associate CCF coordinates.")
    for column in CCF_COLUMNS:
        if column in channels:
            mapped = result[channel_key].map(channels[column])
            result[column] = result[column].combine_first(mapped) if column in result else mapped
    return result


def _coordinates(samples: pd.DataFrame) -> pd.DataFrame:
    return samples.reindex(columns=CCF_COLUMNS).apply(pd.to_numeric, errors="coerce")


def coordinate_availability(samples: pd.DataFrame) -> tuple[int, int]:
    coordinates = _coordinates(samples)
    valid = np.isfinite(coordinates).all(axis=1) & (coordinates >= 0).all(axis=1)
    return int(valid.sum()), len(samples)


def load_obj_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read OBJ vertices and triangulate polygon faces, including negative indices."""
    vertices, faces = [], []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            try:
                if fields[0] == "v":
                    if len(fields) < 4:
                        raise ValueError("vertex needs three coordinates")
                    vertices.append([float(value) for value in fields[1:4]])
                elif fields[0] == "f":
                    indices = [int(value.split("/")[0]) for value in fields[1:]]
                    if len(indices) < 3 or 0 in indices:
                        raise ValueError("face needs at least three nonzero indices")
                    indices = [index - 1 if index > 0 else len(vertices) + index for index in indices]
                    faces.extend([indices[0], indices[i], indices[i + 1]] for i in range(1, len(indices) - 1))
            except (ValueError, IndexError) as error:
                raise ValueError(f"Invalid OBJ mesh at line {line_number}: {error}") from error
    points = np.asarray(vertices, dtype=float)
    triangles = np.asarray(faces, dtype=int)
    if not len(points) or not len(triangles):
        raise ValueError("The OBJ mesh needs vertices and faces.")
    if not np.isfinite(points).all() or triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError("The OBJ mesh contains invalid coordinates or face indices.")
    return points, triangles


def download_brain_mesh(path: str | Path) -> Path:
    """Explicitly fetch the Allen CCF 2017 root mesh, at most 100 MiB.

    Uses the HTTPS equivalent of ReferenceSpaceApi's structure-mesh URL. Existing
    valid files are reused; partial or malformed downloads never replace a file.
    """
    destination = Path(path).expanduser()
    if destination.exists():
        load_obj_mesh(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".obj", delete=False) as output:
            temporary = Path(output.name)
            with urlopen(MESH_URL, timeout=30) as response:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 100 * 1024 * 1024:
                        raise ValueError("Atlas mesh exceeds the 100 MiB download limit.")
                    output.write(chunk)
        load_obj_mesh(temporary)
        temporary.replace(destination)
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_brain_figure(
    samples: pd.DataFrame,
    activity: pd.Series,
    mesh_path: str | Path | None = None,
    *,
    synthetic: bool = False,
    activity_label: str = "Firing rate (Hz)",
) -> go.Figure:
    """Show indexed sample activity at valid CCF coordinates without inventing positions."""
    if not samples.index.is_unique or not activity.index.is_unique:
        raise ValueError("Sample and activity IDs must be unique.")
    coordinates = _coordinates(samples)
    values = pd.to_numeric(activity.reindex(samples.index), errors="coerce")
    valid = np.isfinite(coordinates).all(axis=1) & (coordinates >= 0).all(axis=1) & np.isfinite(values)
    if not valid.any():
        raise ValueError("3D view unavailable: no samples have valid CCF coordinates and activity in this window.")
    coordinates, values = coordinates.loc[valid], values.loc[valid]
    figure = go.Figure()
    if mesh_path is not None:
        vertices, faces = load_obj_mesh(mesh_path)
        figure.add_trace(go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color="#9eb3c8", opacity=0.12, name="Allen CCF 2017 brain",
            hoverinfo="skip", showscale=False,
        ))
    selected_samples = samples.reindex(coordinates.index)
    regions = selected_samples.get("ecephys_structure_acronym", selected_samples.get("structure_acronym", pd.Series("Unknown", index=coordinates.index))).fillna("Unknown")
    figure.add_trace(go.Scatter3d(
        x=coordinates.iloc[:, 0], y=coordinates.iloc[:, 1], z=coordinates.iloc[:, 2],
        mode="markers", name="Synthetic samples" if synthetic else "Recording units",
        customdata=np.column_stack([coordinates.index.astype(str), regions.astype(str), values]),
        marker=dict(size=5, color=values.to_numpy(), colorscale="Viridis", opacity=0.9,
                    colorbar=dict(title=activity_label)),
        hovertemplate="Sample %{customdata[0]}<br>Region %{customdata[1]}<br>Activity %{customdata[2]:.3f}<br>AP %{x:.0f} μm · DV %{y:.0f} μm · LR %{z:.0f} μm<extra></extra>",
    ))
    caveat = "Synthetic positions and activity; not anatomical observations." if synthetic else "Positions estimate each unit's peak recording channel in Allen CCF."
    if mesh_path is None:
        caveat += " No brain surface loaded."
    omitted = len(samples) - len(coordinates)
    if omitted:
        caveat += f" {omitted} samples omitted for missing coordinates or activity."
    figure.update_layout(
        title="Synthetic activity in 3D" if synthetic else "Brain activity in Allen CCF",
        scene=dict(xaxis_title="Anterior → posterior (μm)", yaxis_title="Dorsal → ventral (μm)",
                   zaxis_title="Left → right (μm)", aspectmode="data"),
        margin=dict(l=0, r=0, t=45, b=65), height=640,
        annotations=[dict(text=caveat, x=0, y=-0.08, xref="paper", yref="paper", showarrow=False, align="left")],
        uirevision="allen-ccf", showlegend=False,
    )
    return figure
