# Working with the Allen Neuropixels datasets

Two separate releases, two separate cache classes, two incompatible session objects.
Numbers below come from the metadata tables downloaded into `data/`, not from the docs.

## Which one you want

**Visual Coding Neuropixels** (2019) is passive viewing. A head-fixed mouse runs on a wheel
and watches gratings, natural scenes, and movies. No task, no reward, no licking.
58 sessions from 58 mice, one session each. 32 sessions ran the `brain_observatory_1.1`
stimulus set (matched to the two-photon Visual Coding release) and 26 ran
`functional_connectivity`, which trades stimulus variety for more repeats plus dot motion.

**Visual Behavior Neuropixels** (2022) is a change detection task. The mouse licks when the
repeating image changes and gets water for correct licks. 153 recording sessions from 81 mice,
plus 3,271 behavior-only training sessions from those same mice, so you can trace each animal's
learning history before the recording day. 319,013 units, 262,177 of them labelled `good`.
905 probe insertions across probeA through probeF.

The probes go straight down through cortex, so both datasets hand you subcortex for free.
In Visual Behavior the largest yields are CA1 (42,687 units), DG (22,484) and APN (22,355)
before you reach a visual area, then VISp (21,567), VISpm, VISl, VISal, VISam, VISrl. Filter by
`structure_acronym` early or half your units will be hippocampus.

If your question is about stimulus tuning, use Visual Coding. If it is about behavior, choice,
or experience, use Visual Behavior.

## Visual Coding: getting started

```python
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

cache = EcephysProjectCache.from_warehouse(
    manifest="data/visual-coding-neuropixels/manifest.json"
)
sessions = cache.get_session_table()          # 58 rows
session = cache.get_session_data(sessions.index[0])   # downloads one NWB
```

The session object carries its own analysis helpers, which is the main reason to prefer this
dataset for tuning work:

```python
session.units                      # DataFrame, one row per unit
session.spike_times                # dict: unit_id -> np.array of times
session.stimulus_presentations     # DataFrame, one row per stimulus flash
session.presentationwise_spike_counts(bin_edges, stimulus_presentation_ids, unit_ids)
session.conditionwise_spike_statistics(stimulus_presentation_ids, unit_ids)
session.get_stimulus_table("drifting_gratings")
session.get_lfp(probe_id)          # separate download, one file per probe
```

`presentationwise_spike_counts` returns an xarray with dimensions
`(stimulus_presentation_id, time_relative_to_stimulus_onset, unit_id)`. That is the workhorse.
Almost every PSTH you want starts there.

## Visual Behavior: getting started

```python
import os
from allensdk.brain_observatory.behavior.behavior_project_cache import (
    VisualBehaviorNeuropixelsProjectCache,
)

cache = VisualBehaviorNeuropixelsProjectCache.from_s3_cache(
    cache_dir=os.environ["ALLENSDK_CACHE_DIR"]
)
sessions = cache.get_ecephys_session_table(filter_abnormalities=False)   # 153 rows
session = cache.get_ecephys_session(ecephys_session_id=sessions.index[0])
```

The session object is a different class with different accessors. Units and channels are
methods here, not properties:

```python
session.get_units()                # method, not a property
session.get_channels()
session.spike_times                # dict, same shape as Visual Coding
session.stimulus_presentations     # has is_change, image_name, omitted, trials_id
session.trials                     # one row per change-detection trial
session.licks
session.rewards
session.running_speed
session.eye_tracking
session.optotagging_table          # Sst/Vip ChR2 mice only
session.get_performance_metrics()
session.get_lfp(probe_id)
```

`get_units()` returns quality metrics but no anatomy, so join it to the channel table to find
out where each unit sat. The key is `peak_channel_id` against the channels index:

```python
units = session.get_units(
    filter_by_validity=True,       # keeps quality == "good" only
    filter_out_of_brain_units=True,
    amplitude_cutoff_maximum=0.1,
    presence_ratio_minimum=0.9,
    isi_violations_maximum=0.5,
)
channels = session.get_channels()
units = units.merge(channels, left_on="peak_channel_id", right_index=True)
```

If you only need metadata and not spikes, skip the NWB download entirely.
`cache.get_unit_table()` reads the 134 MB `units.csv` and already carries `structure_acronym`
plus CCF coordinates for all 319,013 units.

There is no `presentationwise_spike_counts` on this class. Binning spikes against
`stimulus_presentations.start_time` is on you. Write that helper once and reuse it.

## Gotchas

**`get_ecephys_session_table()` hides 50 of the 153 sessions by default.** The signature is
`get_ecephys_session_table(filter_abnormalities=True)`, and it drops every session with a
non-null `abnormal_histology` (49 sessions) or `abnormal_activity` (12 sessions) flag.
That is why the table comes back with 103 rows. Pass `filter_abnormalities=False` and read the
two flag columns yourself if you want to decide per session.

**`session.get_units()` applies no quality filter by default.** The session method defaults
`filter_by_validity=False` and `filter_out_of_brain_units=False`, even though the `Probes`
helper underneath defaults both to `True`. Out of the box you get every unit the sorter emitted,
including ones on channels outside the brain. Setting `filter_by_validity=True` also deletes the
`quality` column from the result, so grab it first if you want to count what you dropped.

**Visual Coding's first `get_session_table()` call downloads about 58 MB.** It builds
`unit_count` and `ecephys_structure_acronyms` by pulling `units.csv` (51 MB), `channels.csv`,
and `probes.csv` from the warehouse. Expect a few minutes with no useful progress output.
The raw `sessions.csv` on disk has none of those derived columns, so read it through the cache.

**Two thirds of Visual Behavior sessions are transgenic.** 59 are Sst-IRES-Cre;Ai32,
45 are Vip-IRES-Cre;Ai32, and 49 are wild type. The Cre lines carry ChR2 for optotagging.
Pooling all 153 sessions means pooling three genotypes, so check `genotype` before you do.

**LFP costs more than the spikes do.** A Visual Behavior session NWB runs 2.1 to 3.3 GB.
Each probe's LFP file is a separate 4.6 GB download that `get_lfp(probe_id)` starts without
asking, so a full session's LFP is roughly 10x the session itself. Fetch it per probe, for the
probes you actually care about.

**Do not run the `!pip install allensdk` cells in the bundled notebook.** The flake pins
numpy 1.23.5 and pandas 1.5.3 to match allensdk 2.16.2. pip will happily upgrade numpy and
break every compiled extension in `.venv`.

## Where the disk goes

The AllenSDK notebook says 524 GB for the full Visual Behavior release. That covers the 153
session NWBs and nothing else. I sampled the manifest with HTTP HEAD requests and the real
totals look like this:

| Files | Count | Median each | Estimated total |
|---|---|---|---|
| `ecephys_session_*.nwb` | 153 | 2.7 GB | 415 GB |
| `probe_*_lfp.nwb` | 869 | 4.6 GB | 3,970 GB |
| `behavior_session_*.nwb` | 3,271 | 0.19 GB | 615 GB |

So the complete release is closer to 5 TB, and LFP is 80% of it. Both caches download lazily,
one file per request, and keep whatever they fetch. Run `du -sh data/` before you write a loop
over sessions.
