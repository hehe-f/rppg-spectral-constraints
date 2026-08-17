"""Trainer for the official RhythmFormer backbone.

The backbone and its baseline loss are adapted from the MIT-licensed official
repository: https://github.com/zizheng-guo/RhythmFormer.  This trainer adds
the Toolbox's checkpoint initialization, frequency/PSD plug-in losses,
record-level validation HR-MAE selection, deterministic seed naming, and
saved test outputs without changing the RhythmFormer architecture.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from evaluation.metrics import calculate_metrics
from neural_methods.loss.FrequencyPriorLoss import (
    band_outside_energy_ratio,
    normalized_band_psd_loss,
)
from neural_methods.loss.RhythmFormerLossComputer import RhythmFormer_Loss
from neural_methods.model.RhythmFormer import RhythmFormer
from neural_methods.trainer.BaseTrainer import BaseTrainer


class RhythmFormerTrainer(BaseTrainer):
    """Fine-tune RhythmFormer with an optional Freq+PSD objective."""

    def __init__(self, config, data_loader):
        super().__init__()
        self.config = config
        self.device = torch.device(config.DEVICE)
        self.max_epoch_num = int(config.TRAIN.EPOCHS)
        self.model_dir = config.MODEL.MODEL_DIR
        self.model_file_name = str(config.TRAIN.MODEL_FILE_NAME)
        seed = str(os.environ.get("RPPG_SEED", "")).strip()
        if seed and "_seed" not in self.model_file_name.lower():
            self.model_file_name += f"_seed{seed}"
        self.chunk_len = int(config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH)
        self.frame_rate = float(config.TRAIN.DATA.FS)
        self.diff_flag = int(
            str(config.TRAIN.DATA.PREPROCESS.LABEL_TYPE) == "DiffNormalized"
        )
        self.min_valid_loss = None
        self.best_epoch = 0

        self.model = self._build_model().to(self.device)
        self.model = torch.nn.DataParallel(
            self.model, device_ids=list(range(config.NUM_OF_GPU_TRAIN))
        )

        if config.TOOLBOX_MODE == "train_and_test":
            self._load_initialization_checkpoint()
            if data_loader["train"] is None:
                raise ValueError("No data for RhythmFormer training")
            self.num_train_batches = len(data_loader["train"])
            self.criterion = RhythmFormer_Loss()
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=float(config.TRAIN.LR), weight_decay=0.0
            )
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=float(config.TRAIN.LR),
                epochs=self.max_epoch_num,
                steps_per_epoch=self.num_train_batches,
            )
        elif config.TOOLBOX_MODE != "only_test":
            raise ValueError("RhythmFormer trainer received an unsupported mode")

    def _build_model(self):
        height = int(self.config.TRAIN.DATA.PREPROCESS.RESIZE.H)
        width = int(self.config.TRAIN.DATA.PREPROCESS.RESIZE.W)
        kwargs = {
            "frame": self.chunk_len,
            "image_size": (self.chunk_len, height, width),
        }
        if self.chunk_len != 160 or int(self.frame_rate) != 30:
            topk = max(4, 4 * (self.chunk_len // int(self.frame_rate) * 2))
            kwargs["topks"] = (topk, max(1, topk // 2), max(1, topk // 4))
        return RhythmFormer(**kwargs)

    @staticmethod
    def _checkpoint_state(path, device):
        state = torch.load(path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict) or not state:
            raise ValueError(f"Unsupported RhythmFormer checkpoint: {path}")
        return state

    def _load_state_compatible(self, path):
        state = self._checkpoint_state(path, self.device)
        model_keys = set(self.model.state_dict())
        candidates = [state]
        if all(not key.startswith("module.") for key in state):
            candidates.append({f"module.{key}": value for key, value in state.items()})
        if all(key.startswith("module.") for key in state):
            candidates.append({key[7:]: value for key, value in state.items()})
        for candidate in candidates:
            if set(candidate) == model_keys:
                self.model.load_state_dict(candidate, strict=True)
                return
        missing = sorted(model_keys - set(state))[:5]
        unexpected = sorted(set(state) - model_keys)[:5]
        raise ValueError(
            "RhythmFormer checkpoint is incompatible: "
            f"missing={missing}, unexpected={unexpected}"
        )

    def _load_initialization_checkpoint(self):
        path = str(getattr(self.config.TRAIN, "INIT_MODEL_PATH", "") or "").strip()
        if not path:
            return
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        self._load_state_compatible(path)
        print(f"Loaded RhythmFormer initialization checkpoint: {path}")

    @staticmethod
    def _normalize_waveform(waveform):
        mean = waveform.mean(dim=-1, keepdim=True)
        std = waveform.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (waveform - mean) / std

    def _base_loss(self, prediction, label, epoch):
        losses = [
            self.criterion(
                prediction[index],
                label[index],
                epoch,
                self.frame_rate,
                self.diff_flag,
            )
            for index in range(prediction.shape[0])
        ]
        return torch.stack(losses).mean()

    def train(self, data_loader):
        train_losses = []
        valid_losses = []
        epoch_lrs = []
        for epoch in range(self.max_epoch_num):
            print(f"\n====Training Epoch: {epoch}====")
            self.model.train()
            batch_total = []
            batch_base = []
            batch_freq = []
            batch_psd = []
            tbar = tqdm(data_loader["train"], ncols=80)
            for batch in tbar:
                data = batch[0].float().to(self.device)
                label = batch[1].float().to(self.device)
                self.optimizer.zero_grad()
                prediction = self._normalize_waveform(self.model(data))
                loss_base = self._base_loss(prediction, label, epoch)

                low = float(self.config.TRAIN.LOSS.FREQ_BAND_LOW)
                high = float(self.config.TRAIN.LOSS.FREQ_BAND_HIGH)
                freq_weight = float(self.config.TRAIN.LOSS.FREQ_PRIOR_WEIGHT)
                psd_weight = float(self.config.TRAIN.LOSS.PSD_ALIGN_WEIGHT)
                loss_freq = torch.zeros((), device=self.device)
                loss_psd = torch.zeros((), device=self.device)
                if freq_weight > 0:
                    loss_freq = band_outside_energy_ratio(
                        prediction, fs=self.frame_rate, band_low=low, band_high=high
                    )
                if psd_weight > 0:
                    loss_psd = normalized_band_psd_loss(
                        prediction,
                        label,
                        fs=self.frame_rate,
                        band_low=low,
                        band_high=high,
                        loss_type=str(self.config.TRAIN.LOSS.PSD_LOSS_TYPE),
                    )
                loss = loss_base + freq_weight * loss_freq + psd_weight * loss_psd
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()

                batch_total.append(float(loss.detach()))
                batch_base.append(float(loss_base.detach()))
                batch_freq.append(float(loss_freq.detach()))
                batch_psd.append(float(loss_psd.detach()))
                tbar.set_postfix(loss=f"{batch_total[-1]:.4f}")

            train_losses.append(float(np.mean(batch_total)))
            epoch_lrs.append(self.scheduler.get_last_lr())
            print(
                "Epoch loss components: "
                f"base={np.mean(batch_base):.6f}, "
                f"freq_prior={np.mean(batch_freq):.6f}, "
                f"weighted_freq={freq_weight * np.mean(batch_freq):.6f}, "
                f"psd_align={np.mean(batch_psd):.6f}, "
                f"weighted_psd={psd_weight * np.mean(batch_psd):.6f}, "
                f"total={np.mean(batch_total):.6f}"
            )
            self.save_model(epoch)

            if not self.config.TEST.USE_LAST_EPOCH:
                valid_loss = float(self.valid(data_loader))
                valid_losses.append(valid_loss)
                print(f"Validation selection metric:{valid_loss:.6f}")
                if self.min_valid_loss is None or valid_loss < self.min_valid_loss:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print(f"Update best model! Best epoch: {self.best_epoch}")

        if not self.config.TEST.USE_LAST_EPOCH:
            print(
                f"best trained epoch: {self.best_epoch}, "
                f"min_val_loss: {self.min_valid_loss}"
            )
        if bool(self.config.TRAIN.PLOT_LOSSES_AND_LR):
            self.plot_losses_and_lrs(
                train_losses, valid_losses, epoch_lrs, self.config
            )

    def valid(self, data_loader):
        if data_loader["valid"] is None:
            raise ValueError("No data for RhythmFormer validation")
        print("\n====Validating===")
        selection = self._model_selection_metric()
        record_mode = selection == "record_hr_mae"
        chunk_errors = []
        base_losses = []
        record_predictions = {}
        record_labels = {}
        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(data_loader["valid"], ncols=80):
                data = batch[0].float().to(self.device)
                label = batch[1].float().to(self.device)
                prediction = self._normalize_waveform(self.model(data))
                if selection == "loss":
                    base_losses.append(
                        float(self._base_loss(prediction, label, self.max_epoch_num))
                    )
                elif record_mode:
                    for index in range(prediction.shape[0]):
                        record_id = str(batch[2][index])
                        chunk_id = int(batch[3][index])
                        record_predictions.setdefault(record_id, {})[chunk_id] = prediction[index].cpu()
                        record_labels.setdefault(record_id, {})[chunk_id] = label[index].cpu()
                else:
                    value = self._validation_hr_mae(
                        prediction,
                        label,
                        fs=self.config.VALID.DATA.FS,
                        label_type=self.config.VALID.DATA.PREPROCESS.LABEL_TYPE,
                    )
                    if value is not None:
                        chunk_errors.append(value)

        if selection == "loss":
            return float(np.mean(base_losses))
        if record_mode:
            value = self._validation_record_hr_mae(
                record_predictions,
                record_labels,
                fs=self.config.VALID.DATA.FS,
                label_type=self.config.VALID.DATA.PREPROCESS.LABEL_TYPE,
            )
            print("validation record HR MAE: ", value)
            return value
        if not chunk_errors:
            raise ValueError("No finite validation HR-MAE values")
        value = float(np.mean(chunk_errors))
        print("validation HR MAE: ", value)
        return value

    def test(self, data_loader):
        if data_loader["test"] is None:
            raise ValueError("No data for RhythmFormer testing")
        print("\n===Testing===")
        if self.config.TOOLBOX_MODE == "only_test":
            path = str(self.config.INFERENCE.MODEL_PATH)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            self._load_state_compatible(path)
            print("Testing uses pretrained model!")
        elif self.config.TEST.USE_LAST_EPOCH:
            path = os.path.join(
                self.model_dir,
                f"{self.model_file_name}_Epoch{self.max_epoch_num - 1}.pth",
            )
            self._load_state_compatible(path)
            print("Testing uses last epoch as non-pretrained model!")
        else:
            path = os.path.join(
                self.model_dir, f"{self.model_file_name}_Epoch{self.best_epoch}.pth"
            )
            self._load_state_compatible(path)
            print("Testing uses best validation HR-MAE checkpoint!")
        print(path)

        predictions = {}
        labels = {}
        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(data_loader["test"], ncols=80):
                data = batch[0].float().to(self.device)
                label = batch[1].float().to(self.device)
                prediction = self._normalize_waveform(self.model(data))
                for index in range(prediction.shape[0]):
                    record_id = batch[2][index]
                    chunk_id = int(batch[3][index])
                    predictions.setdefault(record_id, {})[chunk_id] = prediction[index]
                    labels.setdefault(record_id, {})[chunk_id] = label[index]
        calculate_metrics(predictions, labels, self.config)
        if self.config.TEST.OUTPUT_SAVE_DIR:
            self.save_test_outputs(predictions, labels, self.config)

    def save_model(self, epoch):
        os.makedirs(self.model_dir, exist_ok=True)
        path = os.path.join(
            self.model_dir, f"{self.model_file_name}_Epoch{epoch}.pth"
        )
        torch.save(self.model.state_dict(), path)
        print("Saved Model Path: ", path)
