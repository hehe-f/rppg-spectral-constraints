"""The dataloader for COHFACE dataset.

Details for the COHFACE Dataset see https://www.idiap.ch/en/dataset/cohface

This loader is implemented to be compatible with the current BaseLoader API in this repo
(get_raw_data/split_raw_data/preprocess_dataset_subprocess).

Expected folder structure:

    COHFACE_raw/Main/
      Sub_01/
        0/ data.avi, data.hdf5
        1/ data.avi, data.hdf5
        ...
      Sub_02/...
"""

import os
import re

import cv2
import h5py
import numpy as np

from dataset.data_loader.BaseLoader import BaseLoader


class COHFACELoader(BaseLoader):
    """The data loader for the COHFACE dataset."""

    def __init__(self, name, data_path, config_data):
        super().__init__(name, data_path, config_data)

    def get_raw_data(self, data_path):
        subject_dirs = []
        for name in sorted(os.listdir(data_path)):
            full = os.path.join(data_path, name)
            if os.path.isdir(full):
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

            session_ids = []
            for child in os.listdir(subject_dir):
                child_path = os.path.join(subject_dir, child)
                if os.path.isdir(child_path) and child.isdigit():
                    session_ids.append(int(child))
            session_ids = sorted(session_ids)

            for session_id in session_ids:
                session_dir = os.path.join(subject_dir, str(session_id))
                video_path = os.path.join(session_dir, "data.avi")
                wave_path = os.path.join(session_dir, "data.hdf5")
                if not (os.path.isfile(video_path) and os.path.isfile(wave_path)):
                    continue
                index = subject_id * 100 + session_id
                dirs.append({"index": index, "path": session_dir, "subject": subject_id})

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
        session_dir = data_dirs[i]["path"]
        saved_filename = data_dirs[i]["index"]

        # Read frames
        frames = self.read_video(os.path.join(session_dir, "data.avi"))

        # Read labels
        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        else:
            bvps = self.read_wave(os.path.join(session_dir, "data.hdf5"))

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
    def read_wave(bvp_file):
        """Reads a bvp signal file (HDF5) and returns a 1D numpy array."""
        with h5py.File(bvp_file, "r") as f:
            pulse = f["pulse"][:]
        pulse = np.asarray(pulse).squeeze()
        return pulse
