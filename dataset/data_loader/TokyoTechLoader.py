"""The dataloader for TokyoTech dataset.

This loader is implemented to be compatible with the current BaseLoader API in this repo.

Expected folder structure:

    TokyoTech_raw/Main/
      Sub_01/
        30fps/
          seg_0001to0600/
            0001to0600.avi
            raw_gt_ppg_label.xls
            ...
          seg_0601to1200/...
        300fps/ (ignored by default; usually no xls labels)
      Sub_02/...

Notes:
  - We use the 30fps segments because they contain per-segment ground-truth PPG labels in .xls.
  - Labels are resampled to match the number of video frames.
"""

import os
import re

import cv2
import numpy as np
import pandas as pd

from dataset.data_loader.BaseLoader import BaseLoader


class TokyoTechLoader(BaseLoader):
    """The data loader for the TokyoTech dataset."""

    def __init__(self, name, data_path, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path):
        subject_dirs = []
        for name in sorted(os.listdir(data_path)):
            full = os.path.join(data_path, name)
            if os.path.isdir(full) and name.lower().startswith("sub_"):
                subject_dirs.append(full)

        if not subject_dirs:
            raise ValueError(self.dataset_name + " data paths empty!")

        dirs = []
        for subject_dir in subject_dirs:
            subject_name = os.path.basename(subject_dir)
            m = re.search(r"(\d+)", subject_name)
            if not m:
                continue
            subject_id = int(m.group(1))

            fps_dir = os.path.join(subject_dir, "30fps")
            if not os.path.isdir(fps_dir):
                # Fallback: if 30fps not present, try 300fps (may not have labels).
                fps_dir = os.path.join(subject_dir, "300fps")

            if not os.path.isdir(fps_dir):
                continue

            seg_dirs = []
            for child in sorted(os.listdir(fps_dir)):
                child_path = os.path.join(fps_dir, child)
                if os.path.isdir(child_path) and child.lower().startswith("seg_"):
                    seg_dirs.append(child_path)

            for seg_dir in seg_dirs:
                # Segment file name patterns:
                #  - seg_0001to0600/0001to0600.avi
                #  - raw_gt_ppg_label.xls
                seg_name = os.path.basename(seg_dir)
                seg_token = seg_name.replace("seg_", "")
                avi_path = os.path.join(seg_dir, f"{seg_token}.avi")
                xls_path = os.path.join(seg_dir, "raw_gt_ppg_label.xls")

                if not (os.path.isfile(avi_path) and os.path.isfile(xls_path)):
                    # Without the xls label we cannot evaluate; skip.
                    continue

                # Create a stable unique id for caching.
                # Use subject_id and segment start index if possible.
                start_idx = None
                m2 = re.search(r"(\d+)to(\d+)", seg_token)
                if m2:
                    start_idx = int(m2.group(1))
                if start_idx is None:
                    # Fallback: hash-like stable numeric id from digits.
                    digits = re.findall(r"\d+", seg_token)
                    start_idx = int(digits[0]) if digits else 0

                index = subject_id * 10000 + start_idx
                dirs.append(
                    {
                        "index": index,
                        "path": seg_dir,
                        "subject": subject_id,
                        "avi": avi_path,
                        "label": xls_path,
                    }
                )

        if not dirs:
            raise ValueError(self.dataset_name + " found no recordings!")
        return sorted(dirs, key=lambda d: (d["subject"], d["index"]))

    def split_raw_data(self, data_dirs, begin, end):
        """Split by subject to avoid subject leakage."""

        if begin == 0 and end == 1:
            return data_dirs

        data_info = {}
        for entry in data_dirs:
            subject = entry["subject"]
            if subject not in data_info:
                data_info[subject] = []
            data_info[subject].append(entry)

        subject_list = sorted(data_info.keys())
        num_subjects = len(subject_list)
        start = int(begin * num_subjects)
        stop = int(end * num_subjects)
        # Ensure at least one subject is selected for small smoke splits.
        if stop <= start and end > begin:
            stop = min(start + 1, num_subjects)
        subject_range = list(range(start, stop))

        data_dirs_new = []
        for i in subject_range:
            subject_id = subject_list[i]
            data_dirs_new += data_info[subject_id]
        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        seg_entry = data_dirs[i]
        saved_filename = seg_entry["index"]
        avi_path = seg_entry["avi"]
        xls_path = seg_entry["label"]

        # Read frames
        frames = self.read_video(avi_path)

        # Read labels
        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        else:
            bvps = self.read_wave_xls(xls_path)

        # Align waveform length with the number of frames
        target_length = frames.shape[0]
        if bvps.shape[0] != target_length:
            bvps = BaseLoader.resample_ppg(bvps, target_length)

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

    @staticmethod
    def read_video(video_file):
        """Reads a video file, returns frames(T,H,W,3)."""
        cap = cv2.VideoCapture(video_file)
        success, frame = cap.read()
        frames = []
        while success:
            frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)
            frame = np.asarray(frame)
            frame[np.isnan(frame)] = 0
            frames.append(frame)
            success, frame = cap.read()
        cap.release()
        return np.asarray(frames)

    @staticmethod
    def read_wave_xls(xls_file):
        """Reads a PPG label stored in .xls and returns a 1D numpy array."""
        df = pd.read_excel(xls_file, header=None, engine="xlrd")
        values = df.to_numpy().squeeze()
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        values[np.isnan(values)] = 0
        return values
