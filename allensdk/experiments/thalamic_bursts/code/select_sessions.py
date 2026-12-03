"""Choose the VBN sessions for the thalamic burst experiment (runs locally, metadata only).

One session per mouse: the session with the most QC-passing thalamic units, so that mice are
the unit of replication. Writes, next to this script's experiment folder:

  results/sessions_selected.csv   session table with per-group unit counts and histology flag
  droplet/download.txt            aria2c input file (URL, target dir, file name)
  droplet/hashes.json             BLAKE2b hashes from the Allen manifest, keyed by session id

Usage: python select_sessions.py <vbn_metadata_dir> <manifest.json>
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
from regions import ACRONYM_TO_GROUP, THALAMUS_GROUPS  # noqa: E402

QC = dict(amplitude_cutoff=0.1, presence_ratio=0.9, isi_violations=0.5)


def main() -> None:
    meta_dir, manifest_path = Path(sys.argv[1]), Path(sys.argv[2])
    units = pd.read_csv(
        meta_dir / "units.csv",
        usecols=["ecephys_session_id", "structure_acronym", "quality", "amplitude_cutoff",
                 "presence_ratio", "isi_violations"],
    )
    sessions = pd.read_csv(meta_dir / "ecephys_sessions.csv", index_col="ecephys_session_id")
    units["group"] = units.structure_acronym.map(ACRONYM_TO_GROUP).fillna("other")
    qc = (
        (units.quality == "good")
        & (units.amplitude_cutoff < QC["amplitude_cutoff"])
        & (units.presence_ratio > QC["presence_ratio"])
        & (units.isi_violations < QC["isi_violations"])
    )
    counts = units[qc].groupby(["ecephys_session_id", "group"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=sorted(set(counts.columns) | set(THALAMUS_GROUPS)), fill_value=0)
    counts["n_thal_qc"] = counts[THALAMUS_GROUPS].sum(axis=1)
    counts["n_thal_any"] = (
        units[units.group.isin(THALAMUS_GROUPS)].groupby("ecephys_session_id").size()
        .reindex(counts.index, fill_value=0)
    )
    counts = counts.rename(columns={g: f"n_{g}" for g in counts.columns if not g.startswith("n_")})

    table = sessions.join(counts, how="inner")
    table = table[table.n_thal_qc >= 20]
    table["n_LGd_LP"] = table.n_LGd + table.n_LP
    best = (
        table.sort_values(["n_thal_qc", "n_LGd_LP"], ascending=False)
        .groupby("mouse_id").head(1).sort_index()
    )
    best["thalamus_histology_flag"] = best.abnormal_histology.fillna("").str.contains("Thalamus")
    keep = ["mouse_id", "genotype", "sex", "age_in_days", "session_type", "image_set",
            "experience_level", "session_number", "abnormal_histology", "abnormal_activity",
            "file_id", "thalamus_histology_flag", "n_thal_qc", "n_thal_any"]
    keep += [f"n_{g}" for g in THALAMUS_GROUPS + ["VISp", "VIS_higher", "SC_MRN"]]
    out = best[keep]
    (EXP / "results").mkdir(exist_ok=True)
    out.to_csv(EXP / "results" / "sessions_selected.csv")

    manifest = json.loads(manifest_path.read_text())["data_files"]
    lines, hashes = [], {}
    for sid, row in out.iterrows():
        entry = manifest[str(int(row.file_id))]
        assert str(sid) in entry["url"], (sid, entry["url"])
        lines += [entry["url"], f"  dir=/data/vbn/nwb/{sid}", f"  out=ecephys_session_{sid}.nwb"]
        hashes[str(sid)] = entry["file_hash"]
    (EXP / "droplet").mkdir(exist_ok=True)
    (EXP / "droplet" / "download.txt").write_text("\n".join(lines) + "\n")
    (EXP / "droplet" / "hashes.json").write_text(json.dumps(hashes, indent=1))

    print(f"{len(out)} sessions, {out.mouse_id.nunique()} mice, "
          f"{int(out.n_thal_qc.sum())} QC thalamic units "
          f"({int(out.n_thal_any.sum())} before QC), "
          f"{int(out.thalamus_histology_flag.sum())} with thalamic histology flag")
    print(out[[f"n_{g}" for g in THALAMUS_GROUPS]].sum().to_string())


if __name__ == "__main__":
    main()
