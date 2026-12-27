# Data

**NASA C-MAPSS Turbofan Engine Degradation Simulation** (NASA Prognostics Center of Excellence).

Source: https://data.nasa.gov/docs/legacy/CMAPSSData.zip (also on Kaggle: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps).
The three FD001 files are included in this folder.
These files are small and **stay in the repository** (the online app needs `test_FD001.txt`).

| File | Content |
|---|---|
| `train_FD001.txt` | 100 engines, recorded every cycle until failure |
| `test_FD001.txt` | 100 other engines, recording stops before failure |
| `RUL_FD001.txt` | True remaining useful life of each test engine |

Each row = one engine at one cycle: `unit`, `cycle`, 3 operational settings, 21 sensors. No header.
