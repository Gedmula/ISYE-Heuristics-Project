# Extra tuning instances (DOE extension only; never the official test set)

Made by `code/doe_ext/make_instances.py`: the structure of the official set, jobs resampled from the pooled jobs of the official instances of the same size and class, so none of them is an official instance.

| File | Jobs | Machines | Q | Scenario | Source |
|---|---|---|---|---|---|
| E1_200Jobs_Loose | 200 | 2 | 20 | loose | jobs drawn with replacement from the official 200-job Loose instances, seed 61001 |
| E2_200Jobs_Moderate | 200 | 2 | 20 | moderate | jobs drawn with replacement from the official 200-job Moderate instances, seed 61002 |
| E3_200Jobs_Tight | 200 | 2 | 20 | tight | jobs drawn with replacement from the official 200-job Tight instances, seed 61003 |
| E4_100Jobs_Moderate | 100 | 2 | 20 | moderate | jobs drawn with replacement from the official 100-job Moderate instances, seed 61004 |
