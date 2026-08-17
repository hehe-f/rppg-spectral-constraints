# Dataset access and protocol

The datasets used by this project are not redistributed. They contain facial videos and physiological labels and must be obtained from their original providers under the providers' terms. Cite the corresponding dataset publications in any derivative work.

## Expected paths

The experiment YAML files use paths relative to the repository root by default. You may instead set `DATA_PATH` to another local path.

```text
data/
  BUAA-MIHR_raw/
    Main/
      Sub_01/
        [00] lux 1.0/
          frame/
          *_wave.csv
        ...
  TokyoTech-IBI_raw/
    Main/
      Sub_01/
        30fps/
          seg_0001to0600/
            0001to0600.avi
            raw_gt_ppg_label.xls
        ...
  COHFACE_raw/
    Main/
      Sub_01/
        0/
          data.avi
          data.hdf5
        ...
```

`BUAALoader` reads frame folders and either `*_wave.csv` labels or, when available, `PPGData.mat`. `TokyoTechLoader` uses the labelled 30 fps segments. `COHFACELoader` expects `data.avi` and `data.hdf5` with a `pulse` dataset.

## Protocols used in this work

- **BUAA-MIHR:** 13 subjects. The main reported protocol uses illumination indices 5--10, with subjects 1--9 for train/validation and subjects 10--13 for testing. The audit configurations also include five subject-disjoint folds spanning all 13 subjects.
- **TokyoTech-IBI:** the labelled 30 fps branch of the locally authorized research subset, covering nine subjects. The fixed subject-disjoint split is 4/2/3 subjects for train/validation/test.
- **COHFACE:** 40 subjects with a 24/8/8 subject-disjoint train/validation/test split. The loader processes only sessions containing both `data.avi` and `data.hdf5`.

The names `BUAA-MIHR` and `TokyoTech-IBI` denote the project-specific subsets/protocols used here. They are not claims to provide, replace, or redistribute the full BUAA or TokyoTech datasets.

## Local caches

Preprocessing produces arrays and CSV file lists under `PreprocessedData/`. These caches may be large and can include data-derived information, so they must remain local. They are ignored by Git.
