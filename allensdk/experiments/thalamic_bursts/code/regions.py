"""Region groups and colours shared by every script in this experiment.

Groups follow allensdk/scripts/vbn_cache.py so results line up with the earlier VBN
experiments. Thalamic nuclei are also kept at the finer level in NUCLEUS_ORDER.
"""

REGION_GROUPS = {
    "LGd": ["LGd", "LGd-sh", "LGd-co", "LGd-ip"],
    "LP": ["LP"],
    "MG": ["MGv", "MGd", "MGm"],
    "post_thal": ["SGN", "PIL", "POL", "PoT", "PP"],
    "other_thal": ["TH", "Eth", "LGv", "IntG", "IGL", "SPFp", "DT", "VPLpc", "LT", "RT", "LD",
                   "PO", "VPM", "VPL"],
    "VISp": ["VISp"],
    "VIS_higher": ["VISl", "VISal", "VISrl", "VISam", "VISpm", "VISli", "VISmma", "VISmmp",
                   "VISrll", "VIS"],
    "SC_MRN": ["SCig", "SCiw", "SCdg", "SCdw", "SCm", "MRN"],
    "other_midbrain": ["APN", "MB", "NOT", "SNr", "SNc", "PPT", "RN", "NB", "OP", "SAG", "ICe"],
    "hippocampus": ["CA1", "CA2", "CA3", "DG", "DG-mo", "DG-po", "DG-sg", "SUB", "ProS", "POST",
                    "PRE", "HPF"],
}
ACRONYM_TO_GROUP = {a: g for g, acrs in REGION_GROUPS.items() for a in acrs}
THALAMUS_GROUPS = ["LGd", "LP", "MG", "post_thal", "other_thal"]
CORTEX_GROUPS = ["VISp", "VIS_higher"]

COLORS = {
    "LGd": "#2a78d6",
    "LP": "#eb6834",
    "VISp": "#1baf7a",
    "VIS_higher": "#eda100",
    "MG": "#e87ba4",
    "SC_MRN": "#008300",
    "post_thal": "#6250d6",
    "other_thal": "#6250d6",
    "hippocampus": "#e34948",
    "reference": "#8a8984",
}
