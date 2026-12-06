"""BEATs with PretrainedSED's frame-wise strong-label head, loaded from ``BEATs_strong_1``.

Input: a batch of 10 s of 16 kHz mono audio. Output: a probability for each of the 447
strong-label classes on 250 frames of 40 ms. The forward pass is the one PretrainedSED
evaluates the checkpoint with (``BEATsWrapper`` inside ``PredictionsWrapper`` with a
linear head and no sequence model).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from audio_intel.events.beats.classes import STRONG_CLASSES
from audio_intel.events.beats.model import BEATs, BEATsConfig
from torch import nn

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 10 * SAMPLE_RATE
FRAMES_PER_WINDOW = 250
EMBED_DIM = 768


class StrongBeats(nn.Module):
    def __init__(self, n_classes: int = len(STRONG_CLASSES)) -> None:
        super().__init__()
        self.beats = BEATs(BEATsConfig())
        self.strong_head = nn.Linear(EMBED_DIM, n_classes)

    @torch.no_grad()
    def forward(self, waves: torch.Tensor) -> torch.Tensor:
        """``[batch, WINDOW_SAMPLES]`` float audio in -1..1 → ``[batch, 250, classes]``."""
        fbank = self.beats.preprocess(waves).unsqueeze(1)  # batch, 1, time, 128 mel bins
        x = self.beats.extract_features(fbank, do_preprocess=False)[0]  # batch, patches, 768
        if x.size(1) != FRAMES_PER_WINDOW:
            mode = F.adaptive_avg_pool1d if x.size(1) > FRAMES_PER_WINDOW else _linear
            x = mode(x.transpose(1, 2), FRAMES_PER_WINDOW).transpose(1, 2)
        return torch.sigmoid(self.strong_head(x))


def _linear(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="linear")


def load_strong_beats(checkpoint: str, device: str) -> StrongBeats:
    from audio_intel.events.detector import remap_checkpoint_keys

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = StrongBeats()
    model.load_state_dict(remap_checkpoint_keys(state), strict=True)
    return model.eval().to(device)
