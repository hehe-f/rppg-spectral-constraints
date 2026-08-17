import torch
import numpy as np
from torch.autograd import Variable
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from evaluation.post_process import calculate_metric_per_video, calculate_hr_per_video


class BaseTrainer:
    @staticmethod
    def add_trainer_args(parser):
        """Adds arguments to Paser for training process"""
        parser.add_argument('--lr', default=None, type=float)
        parser.add_argument('--model_file_name', default=None, type=str)
        return parser

    def __init__(self):
        pass


    def _model_selection_metric(self):
        cfg = getattr(getattr(self, "config", None), "TRAIN", None)
        return str(getattr(cfg, "MODEL_SELECTION_METRIC", "loss")).strip().lower()

    @staticmethod
    def _diff_flag_from_label_type(label_type):
        if label_type in ["Standardized", "Raw"]:
            return False
        if label_type == "DiffNormalized":
            return True
        raise ValueError("Unsupported label type in validation model selection!")

    def _validation_hr_mae(self, predictions, labels, fs, label_type):
        """Return batch HR MAE for validation-time model selection."""
        pred = predictions.detach().cpu().float().numpy()
        lab = labels.detach().cpu().float().numpy()
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        if lab.ndim == 1:
            lab = lab.reshape(1, -1)
        pred = pred.reshape(pred.shape[0], -1)
        lab = lab.reshape(lab.shape[0], -1)
        batch = min(pred.shape[0], lab.shape[0])
        if batch <= 0:
            return None

        diff_flag = self._diff_flag_from_label_type(label_type)
        errors = []
        for i in range(batch):
            length = min(pred[i].shape[0], lab[i].shape[0])
            if length < 9:
                continue
            try:
                gt_hr, pred_hr, _, _ = calculate_metric_per_video(
                    pred[i][:length],
                    lab[i][:length],
                    fs=float(fs),
                    diff_flag=diff_flag,
                    hr_method="FFT",
                )
            except Exception:
                continue
            if np.isfinite(gt_hr) and np.isfinite(pred_hr):
                errors.append(abs(float(pred_hr) - float(gt_hr)))
        if not errors:
            return None
        return float(np.mean(errors))

    def _validation_record_hr_mae(self, predictions, labels, fs, label_type):
        """Return full-record FFT HR-MAE using the final evaluation protocol.

        ``predictions`` and ``labels`` are nested dictionaries keyed by record
        ID and chunk index. Chunks are concatenated before HR estimation, and
        the same 0.75--2.5 Hz post-processing used at final evaluation is
        applied. This is deliberately distinct from chunk-level ``hr_mae``.
        """
        if set(predictions) != set(labels):
            raise ValueError("Prediction/label record IDs differ in validation")
        diff_flag = self._diff_flag_from_label_type(label_type)
        payloads = []
        for record_id in sorted(predictions):
            pred_chunks = predictions[record_id]
            label_chunks = labels[record_id]
            if set(pred_chunks) != set(label_chunks):
                raise ValueError(f"Prediction/label chunks differ for {record_id}")
            ordered = sorted(pred_chunks)
            pred = torch.cat([pred_chunks[index] for index in ordered], dim=0)
            label = torch.cat([label_chunks[index] for index in ordered], dim=0)
            payloads.append(
                (
                    pred.detach().cpu().float().numpy().reshape(-1),
                    label.detach().cpu().float().numpy().reshape(-1),
                )
            )

        def compute(pair):
            gt_hr, pred_hr = calculate_hr_per_video(
                pair[0],
                pair[1],
                fs=float(fs),
                diff_flag=diff_flag,
                use_bandpass=True,
                hr_method="FFT",
            )
            return abs(float(pred_hr) - float(gt_hr))

        workers = min(8, max(1, len(payloads)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            errors = list(executor.map(compute, payloads))
        errors = [value for value in errors if np.isfinite(value)]
        if not errors:
            raise ValueError("No finite full-record HR errors in validation")
        return float(np.mean(errors))

    def train(self, data_loader):
        pass

    def valid(self, data_loader):
        pass

    def test(self):
        pass

    def save_test_outputs(self, predictions, labels, config):
    
        output_dir = config.TEST.OUTPUT_SAVE_DIR
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        # Filename ID to be used in any output files that get saved
        seed_env = os.environ.get("RPPG_SEED", None)
        # Append seed to output id to prevent multi-seed overwrites
        if seed_env is not None and str(seed_env).strip() != '':
            seed_tag = f'_seed{str(seed_env).strip()}'
        else:
            seed_tag = ''
        if config.TOOLBOX_MODE == 'train_and_test':
            filename_id = self.model_file_name
        elif config.TOOLBOX_MODE == 'only_test':
            model_file_root = config.INFERENCE.MODEL_PATH.split("/")[-1].split(".pth")[0]
            filename_id = model_file_root + "_" + config.TEST.DATA.DATASET
        else:
            raise ValueError('Metrics.py evaluation only supports train_and_test and only_test!')
        if seed_tag and '_seed' not in str(filename_id).lower():
            filename_id = str(filename_id) + seed_tag
        output_path = os.path.join(output_dir, filename_id + '_outputs.pickle')

        data = dict()
        data['predictions'] = predictions
        data['labels'] = labels
        data['label_type'] = config.TEST.DATA.PREPROCESS.LABEL_TYPE
        data['fs'] = config.TEST.DATA.FS

        with open(output_path, 'wb') as handle: # save out frame dict pickle file
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

        print('Saving outputs to:', output_path)

    def plot_losses_and_lrs(self, train_loss, valid_loss, lrs, config):

        output_dir = os.path.join(config.LOG.PATH, config.TRAIN.DATA.EXP_DATA_NAME, 'plots')
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # Filename ID to be used in plots that get saved
        if config.TOOLBOX_MODE == 'train_and_test':
            filename_id = self.model_file_name
        else:
            raise ValueError('Metrics.py evaluation only supports train_and_test and only_test!')
        
        # Create a single plot for training and validation losses
        plt.figure(figsize=(10, 6))
        epochs = range(0, len(train_loss))  # Integer values for x-axis
        plt.plot(epochs, train_loss, label='Training Loss')
        if len(valid_loss) > 0:
            plt.plot(epochs, valid_loss, label='Validation Loss')
        else:
            print("The list of validation losses is empty. The validation loss will not be plotted!")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{filename_id} Losses')
        plt.legend()
        plt.xticks(epochs)

        # Set y-axis ticks with more granularity
        ax = plt.gca()
        ax.yaxis.set_major_locator(MaxNLocator(integer=False, prune='both'))

        loss_plot_filename = os.path.join(output_dir, filename_id + '_losses.pdf')
        plt.savefig(loss_plot_filename, dpi=300)
        plt.close()

        # Create a separate plot for learning rates
        plt.figure(figsize=(6, 4))
        scheduler_steps = range(0, len(lrs))
        plt.plot(scheduler_steps, lrs, label='Learning Rate')
        plt.xlabel('Scheduler Step')
        plt.ylabel('Learning Rate')
        plt.title(f'{filename_id} LR Schedule')
        plt.legend()

        # Set y-axis values in scientific notation
        ax = plt.gca()
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True, useOffset=False))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))  # Force scientific notation

        lr_plot_filename = os.path.join(output_dir, filename_id + '_learning_rates.pdf')
        plt.savefig(lr_plot_filename, bbox_inches='tight', dpi=300)
        plt.close()

        print('Saving plots of losses and learning rates to:', output_dir)
