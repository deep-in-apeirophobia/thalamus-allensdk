import sys
sys.path.insert(0, "/root/allen")
import pandas as pd
from pathlib import Path
from vbn_cache import ROOT, ACRONYM_TO_GROUP
meta = pd.read_csv("/data/vbn/project_metadata/ecephys_sessions.csv").set_index("ecephys_session_id")
rows = []
for d in sorted(ROOT.iterdir()):
    if not (d / "meta.json").exists(): continue
    u = pd.read_parquet(d / "units.parquet")
    u = u[(u.quality == "good") & (u.amplitude_cutoff < 0.1) & (u.presence_ratio > 0.9) & (u.isi_violations < 0.5)]
    c = u.structure_acronym.map(ACRONYM_TO_GROUP).fillna("other").value_counts()
    r = {"ecephys_session_id": int(d.name)}
    r.update({f"n_{g}": int(n) for g, n in c.items()})
    rows.append(r)
t = pd.DataFrame(rows).set_index("ecephys_session_id").fillna(0).astype(int)
cols = ["mouse_id", "genotype", "sex", "age_in_days", "session_type", "image_set", "experience_level", "session_number", "abnormal_histology", "abnormal_activity"]
out = meta.loc[t.index, cols].join(t)
out["thalamus_histology_flag"] = out.abnormal_histology.fillna("").str.contains("Thalamus")
out.to_csv("/data/vbn/sessions_selected.csv")
print(out.drop(columns=["genotype"]).to_string())
