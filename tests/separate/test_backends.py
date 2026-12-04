"""The adapters of the diarization and overlap models, without the models themselves."""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from audio_intel.config import load_config as load_service_config
from audio_intel.jobs.separate_job import SeparationEngine
from audio_intel.separate.models.diarization.nemotron import NemotronDiarizer
from audio_intel.separate.models.embeddings.stub import StubEmbedder
from audio_intel.separate.models.registry import build_diarizer, build_tse
from audio_intel.separate.models.tse.mossformer2 import MossFormer2TSE

SR = 16000


def test_registry_builds_the_new_backends_by_name():
    cfg = {"device": {"device": "cpu"}}
    diarizer = build_diarizer({**cfg, "diarization": {"backend": "nemotron3"}})
    tse = build_tse({**cfg, "tse": {"backend": "mossformer2"}}, embedder=StubEmbedder())

    assert isinstance(diarizer, NemotronDiarizer)
    assert diarizer.model_id == "nvidia/Nemotron-3-Diarization"
    assert isinstance(tse, MossFormer2TSE)
    assert tse.model_id == "alibabasglab/MossFormer2_SS_16K"


def test_mossformer2_refuses_a_folder_without_the_checkpoint(tmp_path: Path):
    tse = MossFormer2TSE({"mossformer2_checkpoint_dir": str(tmp_path)})

    with pytest.raises(FileNotFoundError):
        tse._checkpoint_dir()


def test_mossformer2_falls_back_when_it_cannot_load(tmp_path: Path):
    tse = MossFormer2TSE(
        {"mossformer2_checkpoint_dir": str(tmp_path)}, embedder=StubEmbedder(), device="cpu"
    )
    tse.load()
    mix = (0.2 * np.sin(2 * np.pi * 150 * np.arange(SR) / SR)).astype(np.float32)

    out = tse.extract(mix, SR, target_embedding=StubEmbedder().embed(mix, SR))

    assert tse.load_error
    assert out.shape == mix.shape
    assert np.isfinite(out).all()


def test_mossformer2_runs_the_network_once_over_the_whole_piece():
    torch = pytest.importorskip("torch")
    calls: list[tuple[int, ...]] = []

    def network(x):
        calls.append(tuple(x.shape))
        return [x * 0.5, x * -0.25]

    tse = MossFormer2TSE(device="cpu")
    tse._model = network
    piece = np.linspace(-0.5, 0.5, 3 * SR, dtype=np.float32)

    sources = tse._separate_sources(piece)

    assert calls == [(1, 3 * SR)]
    assert sources.shape == (2, 3 * SR)
    assert sources.dtype == np.float32
    np.testing.assert_allclose(sources[0], piece * 0.5, atol=1e-6)
    np.testing.assert_allclose(sources[1], piece * -0.25, atol=1e-6)
    assert torch.is_tensor(network(torch.zeros(1, 4))[0])


class _Inputs(dict):
    attention_mask = "mask"

    def to(self, *args, **kwargs):
        return self


class _Processor:
    feature_extractor = types.SimpleNamespace(sampling_rate=SR)

    def __init__(self) -> None:
        self.seen: list[tuple[int, int]] = []

    def __call__(self, wav, sampling_rate):
        self.seen.append((len(wav), sampling_rate))
        return _Inputs(input_features=wav)

    def extract_speaker_dict(self, logits, attention_mask):
        assert (logits, attention_mask) == ("logits", "mask")
        return [
            [
                {"Speaker": 1, "Start": 2.0, "End": 3.5},
                {"Speaker": 0, "Start": 0.25, "End": 2.25},
                {"Speaker": 0, "Start": 4.0, "End": 4.0},
            ]
        ]


class _Model:
    device = "cpu"
    dtype = None

    def __call__(self, **inputs):
        return types.SimpleNamespace(logits="logits")


def test_nemotron_turns_become_segments_on_the_callers_timeline():
    pytest.importorskip("torch")
    diarizer = NemotronDiarizer(device="cpu")
    diarizer._processor, diarizer._model, diarizer._loaded = _Processor(), _Model(), True

    result = diarizer.process(np.zeros(5 * SR, dtype=np.float32), SR, offset=10.0, max_speakers=1)

    # Sorted by time, the empty turn dropped, the speaker-count hint ignored.
    assert [(s.local_speaker, s.span.start, s.span.end) for s in result.segments] == [
        ("speaker_0", 10.25, 12.25),
        ("speaker_1", 12.0, 13.5),
    ]
    assert diarizer._processor.seen == [(5 * SR, SR)]


def test_nemotron_says_what_to_do_when_transformers_is_too_old(monkeypatch):
    pytest.importorskip("torch")
    old = types.ModuleType("transformers")
    old.__version__ = "4.57.6"
    monkeypatch.setitem(sys.modules, "transformers", old)

    with pytest.raises(RuntimeError) as failure:
        NemotronDiarizer(device="cpu").load()

    message = str(failure.value)
    assert "transformers 4.57.6" in message
    assert "5.18" in message
    assert "pyannote_community1" in message


def _engine(tmp_path: Path, backend: str) -> SeparationEngine:
    user = tmp_path / f"{backend}.yaml"
    user.write_text(f"diarization:\n  backend: {backend}\n")
    cfg = replace(load_service_config(), separate_config=str(user), jobs_dir=str(tmp_path))
    return SeparationEngine(cfg, providers={"diarization": object(), "embedding": object()})


def test_the_job_borrows_the_services_pyannote_only_when_it_diarizes_with_it(tmp_path: Path):
    assert "diarization" in _engine(tmp_path, "pyannote_community1").providers

    engine = _engine(tmp_path, "nemotron3")

    assert "diarization" not in engine.providers
    assert "embedding" in engine.providers
