"""The dataloader for the BUAA low-light rPPG dataset (folder structure based).

Expected dataset structure:

    Main/
      Sub_01/
        [00] lux 1.0/
          frame/Frame_00001.jpg ...
          *_wave.csv
          (optional) PPGData.mat
        [01] lux 1.6/
          ...
      Sub_02/
        ...

This loader reads the per-frame JPG sequence and a 1D waveform from a *_wave.csv file.
If waveform length differs from the number of frames, it will be resampled to match.
"""

from __future__ import annotations

import glob
import os
import re
from typing import Any, Dict, List

import cv2
import numpy as np

from dataset.data_loader.BaseLoader import BaseLoader


class BUAALoader(BaseLoader):
    """The data loader for the BUAA dataset."""

    def __init__(self, name: str, data_path: str, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path: str) -> List[Dict[str, Any]]:
        subject_dirs = sorted(glob.glob(os.path.join(data_path, "Sub_*")))
        if not subject_dirs:
            raise ValueError(self.dataset_name + " data paths empty!")

        selected_lux = None
        filtering = getattr(self.config_data, "FILTERING", None)
        if filtering is not None and bool(
            getattr(filtering, "SELECT_TASKS", False)
        ):
            selected_lux = {
                int(value)
                for value in getattr(filtering, "TASK_LIST", [])
                if str(value).strip() != ""
            }
            if not selected_lux:
                raise ValueError("BUAA task filtering enabled with an empty TASK_LIST")

        dirs: List[Dict[str, Any]] = []
        for subject_dir in subject_dirs:
            subject_name = os.path.basename(subject_dir)
            subject_match = re.search(r"Sub_(\d+)", subject_name)
            if not subject_match:
                continue
            subject_id = int(subject_match.group(1))

            # Each recording is typically a lux-level folder under a subject folder
            recording_dirs = [
                p
                for p in sorted(glob.glob(os.path.join(subject_dir, "*")))
                if os.path.isdir(p)
            ]
            for recording_dir in recording_dirs:
                recording_name = os.path.basename(recording_dir)
                lux_idx = self._parse_lux_index(recording_name)
                if selected_lux is not None and lux_idx not in selected_lux:
                    continue
                # create a stable unique id for caching
                index = subject_id * 100 + lux_idx
                dirs.append(
                    {
                        "index": index,
                        "path": recording_dir,
                        "subject": subject_id,
                        "recording": recording_name,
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

        subject_range = list(range(int(begin * num_subjects), int(end * num_subjects)))
        data_dirs_new = []
        for i in subject_range:
            subject_id = subject_list[i]
            data_dirs_new += data_info[subject_id]

        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        recording_dir = data_dirs[i]["path"]
        saved_filename = data_dirs[i]["index"]

        # Read Frames
        if "None" in config_preprocess.DATA_AUG:
            frames = self.read_frames_from_dir(os.path.join(recording_dir, "frame"))
        elif "Motion" in config_preprocess.DATA_AUG:
            # Avoid glob because recording_dir contains brackets.
            npy_paths = []
            for name in sorted(os.listdir(recording_dir)):
                path = os.path.join(recording_dir, name)
                if os.path.isfile(path) and name.lower().endswith(".npy"):
                    npy_paths.append(path)
            frames = self.read_npy_video(npy_paths)
        else:
            raise ValueError(
                f"Unsupported DATA_AUG specified for {self.dataset_name} dataset! "
                f"Received {config_preprocess.DATA_AUG}."
            )

        # Read Labels
        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        else:
            bvps = self.read_wave_from_recording_dir(recording_dir)

        # Align waveform length with the number of frames
        target_length = frames.shape[0]
        if bvps.shape[0] != target_length:
            bvps = BaseLoader.resample_ppg(bvps, target_length)

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _label_name_list = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

    @staticmethod
    def _parse_lux_index(recording_name: str) -> int:
        # Example: "[00] lux 1.0" -> 0
        match = re.search(r"\[(\d+)\]", recording_name)
        if match:
            return int(match.group(1))
        return 0

    @staticmethod
    def read_frames_from_dir(frame_dir: str) -> np.ndarray:
        # NOTE: BUAA recording folders contain square brackets (e.g. "[00] lux 1.0").
        # Python's glob treats [] as a character class, so using glob on a path that
        # contains brackets can return an empty list even when files exist.
        # Use os.listdir + suffix filtering to avoid glob pattern parsing.
        try:
            names = os.listdir(frame_dir)
        except FileNotFoundError as e:
            raise ValueError(f"Frame directory not found: {frame_dir}") from e

        frame_paths = sorted(
            os.path.join(frame_dir, name)
            for name in names
            if os.path.isfile(os.path.join(frame_dir, name))
            and name.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not frame_paths:
            raise ValueError(f"No frames found under: {frame_dir}")

        frames = []
        for path in frame_paths:
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f"Failed to read image: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img)
        return np.asarray(frames)

    @staticmethod
    def _read_wave_csv(path: str) -> np.ndarray:
        # The BUAA *_wave.csv appears to be a single column of numeric samples (no header).
        # Be tolerant to comma-separated and whitespace-separated formats.
        try:
            data = np.loadtxt(path, delimiter=",")
        except Exception:
            data = np.loadtxt(path)
        data = np.asarray(data).reshape(-1)
        return data

    def read_wave_from_recording_dir(self, recording_dir: str) -> np.ndarray:
        # Prefer *_wave.csv
        # Avoid glob here for the same reason as frames (recording_dir has brackets).
        try:
            for name in sorted(os.listdir(recording_dir)):
                if name.lower().endswith("_wave.csv"):
                    return self._read_wave_csv(os.path.join(recording_dir, name))
        except FileNotFoundError as e:
            raise ValueError(f"Recording directory not found: {recording_dir}") from e

        # Fallback: try to load from PPGData.mat if present
        mat_path = os.path.join(recording_dir, "PPGData.mat")
        if os.path.exists(mat_path):
            try:
                from scipy.io import loadmat

                mat = loadmat(mat_path)
                # Try common keys; if unknown, take the first 1D numeric vector.
                for key in ["ppg", "PPG", "wave", "Wave", "APH_wave", "bvp", "BVP"]:
                    if key in mat:
                        vec = np.asarray(mat[key]).reshape(-1)
                        if vec.size > 0:
                            return vec
                for value in mat.values():
                    if isinstance(value, np.ndarray) and value.dtype != object:
                        vec = np.asarray(value).reshape(-1)
                        if vec.size > 100:
                            return vec
            except Exception as e:
                raise ValueError(f"Failed to read waveform from {mat_path}: {e}")

        raise ValueError(f"No waveform file found in: {recording_dir} (expected *_wave.csv or PPGData.mat)")
