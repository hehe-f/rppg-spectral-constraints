import torch


def _as_batch_signal(signal: torch.Tensor) -> torch.Tensor:
    x = signal
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if x.dim() != 2:
        x = x.reshape(x.shape[0], -1)
    return x


def band_outside_energy_ratio(
    signal: torch.Tensor,
    fs: float,
    band_low: float = 0.7,
    band_high: float = 3.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Penalize spectral energy outside a target physiological band.

    Args:
        signal: (B, T) or (T,) tensor
        fs: sampling rate (Hz)

    Returns:
        scalar tensor: mean outside_energy / total_energy over batch

    Notes:
        - Scale-invariant (ratio)
        - Works best when 'signal' is a temporal waveform (e.g., PhysNet output)
    """
    if fs is None or fs <= 0:
        raise ValueError("fs must be > 0")

    x = _as_batch_signal(signal)

    # Remove DC per-sample
    x = x - x.mean(dim=-1, keepdim=True)
    T = x.shape[-1]
    if T < 8:
        return torch.zeros((), device=x.device, dtype=x.dtype)

    spec = torch.fft.rfft(x, dim=-1)
    power = spec.real.pow(2) + spec.imag.pow(2)
    freqs = torch.fft.rfftfreq(T, d=1.0 / float(fs)).to(x.device)

    in_band = (freqs >= float(band_low)) & (freqs <= float(band_high))
    in_band = in_band.to(power.dtype)

    total = power.sum(dim=-1) + eps
    inside = (power * in_band).sum(dim=-1)
    outside = total - inside
    ratio = outside / total
    return ratio.mean()


def normalized_band_psd_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    fs: float,
    band_low: float = 0.7,
    band_high: float = 3.0,
    loss_type: str = "mse",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Align predicted and target spectral distributions inside a heart-rate band.

    This is stronger than only penalizing out-of-band energy: two waveforms can both
    lie inside the physiological band while peaking at different heart rates. The
    normalized PSD loss encourages the predicted signal to put energy at the same
    in-band frequencies as the label.
    """
    if fs is None or fs <= 0:
        raise ValueError("fs must be > 0")

    pred = _as_batch_signal(prediction)
    tgt = _as_batch_signal(target)
    if pred.shape[-1] != tgt.shape[-1]:
        length = min(pred.shape[-1], tgt.shape[-1])
        pred = pred[..., :length]
        tgt = tgt[..., :length]
    if pred.shape[0] != tgt.shape[0]:
        batch = min(pred.shape[0], tgt.shape[0])
        pred = pred[:batch]
        tgt = tgt[:batch]

    pred = pred - pred.mean(dim=-1, keepdim=True)
    tgt = tgt - tgt.mean(dim=-1, keepdim=True)
    T = pred.shape[-1]
    if T < 8:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    freqs = torch.fft.rfftfreq(T, d=1.0 / float(fs)).to(pred.device)
    mask = (freqs >= float(band_low)) & (freqs <= float(band_high))
    if not bool(mask.any()):
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    pred_spec = torch.fft.rfft(pred, dim=-1)
    tgt_spec = torch.fft.rfft(tgt, dim=-1)
    pred_power = pred_spec.real.pow(2) + pred_spec.imag.pow(2)
    tgt_power = tgt_spec.real.pow(2) + tgt_spec.imag.pow(2)

    pred_band = pred_power[..., mask]
    tgt_band = tgt_power[..., mask]
    pred_dist = pred_band / (pred_band.sum(dim=-1, keepdim=True) + eps)
    tgt_dist = tgt_band / (tgt_band.sum(dim=-1, keepdim=True) + eps)

    loss_type = str(loss_type).lower()
    if loss_type == "kl":
        return torch.nn.functional.kl_div(
            torch.log(pred_dist + eps), tgt_dist, reduction="batchmean"
        )
    if loss_type == "cosine":
        return 1.0 - torch.nn.functional.cosine_similarity(pred_dist, tgt_dist, dim=-1).mean()
    if loss_type != "mse":
        raise ValueError(f"Unsupported PSD loss type: {loss_type}")
    return torch.mean((pred_dist - tgt_dist).pow(2))

