import allensdk.brain_observatory.behavior.behavior_project_cache as bpc

output_dir = r"./data/visual-behavior-neuropixels"

bc = bpc.VisualBehaviorOphysProjectCache.from_s3_cache(cache_dir=output_dir)

behavior_session_table = bc.get_behavior_session_table()
ophys_session_table = bc.get_ophys_session_table()
experiment_table = bc.get_ophys_experiment_table()

experiment_table.sample(5, random_state=42)
