from __future__ import annotations

import os

import numpy as np
from audio_intel.separate.models.base import SpeakerEmbedder
from audio_intel.separate.models.tse.blind import BlindSeparationTSE

DEFAULT_MODEL_ID = "alibabasglab/MossFormer2_SS_16K"
_NETWORK = "MossFormer2_SS_16K"
_CHECKPOINT_INDEX = "last_best_checkpoint"


class MossFormer2TSE(BlindSeparationTSE):
    """ClearerVoice MossFormer2 (16 kHz, two speakers) as the blind separator of overlap regions.

    It splits two overlapped voices far more cleanly than SepFormer
    (``docs/separate/MODEL_SELECTION.md`` has the numbers). See
    :class:`BlindSeparationTSE` for how a source is chosen.

    Only the network is taken from ``clearvoice``; its file-based wrapper is not
    used. The wrapper decodes anything longer than two seconds in independent
    windows without matching the order of the sources between them, so a voice
    can jump from one output to the other in the middle of a region. Here every
    window goes through the network in one pass.
    """

    name = "mossformer2"

    def __init__(
        self,
        cfg: dict | None = None,
        *,
        embedder: SpeakerEmbedder | None = None,
        device: str = "cuda",
        dtype: str = "float32",
    ) -> None:
        super().__init__(cfg, embedder=embedder, device=device, dtype=dtype)
        cfg = cfg or {}
        self.model_id = str(cfg.get("mossformer2_model") or DEFAULT_MODEL_ID)
        self.checkpoint_dir = cfg.get("mossformer2_checkpoint_dir") or None
        self.model_sample_rate = 16000

    def _checkpoint_dir(self) -> str:
        """The folder with the checkpoint: the configured one, else the Hugging Face cache."""
        if self.checkpoint_dir:
            path = str(self.checkpoint_dir)
        else:
            from huggingface_hub import snapshot_download

            path = snapshot_download(self.model_id)
        # Without this file ClearerVoice tries a download of its own into the folder and,
        # when that fails, goes on with untrained weights and only prints a warning.
        if not os.path.isfile(os.path.join(path, _CHECKPOINT_INDEX)):
            raise FileNotFoundError(f"{_CHECKPOINT_INDEX} not found in {path}")
        return path

    def _load_model(self) -> object:
        import torch
        from clearvoice.network_wrapper import network_wrapper
        from clearvoice.networks import CLS_MossFormer2_SS_16K

        path = self._checkpoint_dir()
        wrapper = network_wrapper()
        wrapper.model_name = _NETWORK
        wrapper.load_args_ss()
        args = wrapper.args
        args.task = "speech_separation"
        args.network = _NETWORK
        args.checkpoint_dir = path

        # ClearerVoice picks the GPU with the most free memory and makes it the current
        # device of the whole process; the device this pipeline was given is put back.
        cuda = torch.cuda.is_available()
        current = torch.cuda.current_device() if cuda else None
        try:
            net = CLS_MossFormer2_SS_16K(args)
        finally:
            if current is not None:
                torch.cuda.set_device(current)

        dev = self.device if (self.device.startswith("cuda") and cuda) else "cpu"
        model = net.model.to(dev).eval()
        self.device = dev
        return model

    def _separate_sources(self, piece: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(piece)).float().unsqueeze(0)
        with torch.inference_mode():
            est = self._model(x.to(self.device))  # one (1, T) tensor per speaker
        return np.stack([src[0].detach().float().cpu().numpy() for src in est], axis=0)
