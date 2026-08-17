# Experiment configurations

The YAML files in this directory are the frozen configurations used for the project experiments. They inherit shared values through the `BASE` field.

- `buaa_improve_final_v3/` and `buaa_improve_final_v3_ablation/`: primary BUAA-MIHR experiments and loss ablations.
- `buaa_audit_20260808/finalcv/`: five-fold subject-disjoint BUAA audit.
- `buaa_audit_20260808/sensitivity/`: physiological-band and PSD-distance sensitivity runs.
- `rhythmformer_cohface_style_v1*`: COHFACE augmentation studies.
- `rhythmformer_tokyotech_*`: TokyoTech-IBI studies.
- `final_cv/`, `strict_split/`, and `*_test/`: additional cross-validation, split checks, and held-out evaluation stages.

Before running a configuration, set the data locations and any initial checkpoint path for your environment. File-list paths under `PreprocessedData/` refer to local preprocessing products and are not distributed.
