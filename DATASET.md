# Dataset Card — UCI ElectricityLoadDiagrams20112014

## Attribution & License
- **Source:** UCI Machine Learning Repository, Dataset ID `321` — `ElectricityLoadDiagrams20112014`.
- **Creator:** Artur Trindade (`artur.trindade@elergone.pt`).
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Redistribution Policy:** Raw 261 MB archive (`data/raw/LD2011_2014.txt.zip`) is excluded from Git via `.gitignore` and downloaded reproducibly by `src/data_pipeline.py`. Only lightweight CC BY 4.0 test/summary CSVs (`demo_data/`) needed for the public Streamlit dashboard are stored in the repository.

## Observed Dataset Characteristics
- **Raw Resolution:** `140,256` 15-minute intervals × `370` clients (`MT_001`–`MT_370`), `0` missing values.
- **Units:** Raw values represent 15-minute power demand in **kW**; converted to hourly energy (**kWh**) by dividing each 15-minute observation by `4` and summing the four intervals per hour (`35,064` total hours from `2011-01-01 00:00:00` to `2014-12-31 23:00:00`).
- **Active Client Ramp-Up Bias:** Only `160` clients recorded non-zero load during 2011, ramping up to `370` clients across `2012–2014`. Training on 2011 aggregate grid load would introduce a structural step-change artifact, so all supervised models strictly use `2012-01-08` through `2014-12-31` (after 168-hour lag warm-up).
- **Zero-Load Grid Hours:** `0` hours with `0` kWh aggregate demand (`mean = 195,556.55` kWh/h, `max = 448,148.75` kWh/h).
- **Client Panel Sample:** Deterministic sample (`seed=42`) of `20` active meters stored in `demo_data/client_summary_ccby4.csv` alongside full hourly grid totals.
