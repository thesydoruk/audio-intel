from __future__ import annotations

import numpy as np
from audio_intel.separate.models._speechbrain import speechbrain_fetch_kwargs
from audio_intel.separate.models.base import SpeakerEmbedder
from audio_intel.separate.models.tse.blind import BlindSeparationTSE


class SepFormerTSE(BlindSeparationTSE):
    """SpeechBrain SepFormer as the blind separator of overlap regions.

    See :class:`BlindSeparationTSE` for how a source is chosen.
    """

    name = "sepformer"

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
        self.model_id = str(cfg.get("sepformer_model", "speechbrain/sepformer-whamr16k"))
        self.model_sample_rate = int(cfg.get("sepformer_sample_rate", 16000))
        self.savedir = str(cfg.get("savedir", "./cache/models/sepformer"))

    def _load_model(self) -> object:
        import torch
        from speechbrain.inference.separation import SepformerSeparation

        dev = (
            self.device if (self.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )
        model = SepformerSeparation.from_hparams(
            source=self.model_id,
            savedir=self.savedir,
            run_opts={"device": dev},
            **speechbrain_fetch_kwargs(),
        )
        model.eval()
        self.device = dev
        return model

    def _separate_sources(self, piece: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(piece)).float().unsqueeze(0)
        with torch.inference_mode():
            est = self._model.separate_batch(x.to(self.device))  # (1, T, n_src)
        return est[0].detach().cpu().numpy().astype(np.float32).T  # (n_src, T)
