"""The upload endpoints over FastAPI's test client: admission, caps, validation."""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - starlette raises RuntimeError without httpx
    TestClient = None  # type: ignore[assignment]

from audio_intel.server.admission import Admission  # noqa: E402

RESULT = {
    "text": "привіт",
    "languages": ["uk"],
    "confidence": 0.9,
    "duration": 1.0,
    "segments": [],
}


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, dict]] = []

    def transcribe(self, path, **kwargs):
        self.calls.append((Path(path).read_bytes(), kwargs))
        return dict(RESULT)

    def embed_speakers(self, path, spans, **kwargs):
        self.calls.append((Path(path).read_bytes(), {"spans": spans, **kwargs}))
        return {"speakers": [{"id": sid, "embedding": [0.1]} for sid in spans]}

    def snapshot(self):
        return {"requests": {"stale": True}}

    def close(self):
        pass


class FakeJobs:
    def __init__(self) -> None:
        self.room = True
        self.submitted: list[tuple[bytes, str, dict]] = []

    def has_room(self):
        return self.room

    def submit_separation(self, upload_path, filename, params):
        self.submitted.append((Path(upload_path).read_bytes(), filename, params))
        Path(upload_path).unlink()
        return type("Job", (), {"id": "job1", "status": "queued"})()

    def snapshot(self):
        return {}

    def close(self):
        pass


def multipart(parts: list[tuple[str, str | None, bytes]], boundary: str = "b0undary") -> bytes:
    out = b""
    for name, filename, payload in parts:
        disposition = f'form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        out += f"--{boundary}\r\nContent-Disposition: {disposition}\r\n\r\n".encode()
        out += payload + b"\r\n"
    return out + f"--{boundary}--\r\n".encode()


@unittest.skipIf(TestClient is None, "fastapi test client not installed")
class UploadApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spool = Path(self.tmp.name) / "uploads"
        app_module = importlib.import_module("audio_intel.server.app")
        self.app_module = app_module
        self.cfg = replace(app_module.cfg, upload_dir=str(self.spool))
        for p in (
            mock.patch.object(app_module, "Transcriber"),
            mock.patch.object(app_module, "JobService"),
            mock.patch.object(app_module, "cfg", self.cfg),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(app_module.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.transcriber = FakeTranscriber()
        self.jobs = FakeJobs()
        app_module.app.state.transcriber = self.transcriber
        app_module.app.state.jobs = self.jobs
        app_module.app.state.admission = Admission(concurrent=1, queue_max=0)

    def post(self, data=None, payload=b"RIFF....", path="/v1/audio/transcriptions"):
        return self.client.post(path, files={"file": ("clip.wav", payload)}, data=data or {})

    def spooled(self) -> list[str]:
        return sorted(p.name for p in self.spool.iterdir())

    def test_transcribes_from_one_spooled_copy_and_removes_it(self) -> None:
        payload = b"x" * (3 * 1024 * 1024 + 5)
        response = self.post({"language": "uk", "align": "true", "temperature": ""}, payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "привіт")
        self.assertEqual(response.json()["languages"], ["uk"])
        stored, kwargs = self.transcriber.calls[0]
        self.assertEqual(stored, payload)
        self.assertEqual(kwargs["override_language"], "uk")
        self.assertTrue(kwargs["align"])
        self.assertFalse(kwargs["diarize"])
        self.assertEqual(self.spooled(), [])
        self.assertEqual(self.app_module.app.state.admission.held, 0)

    def test_sound_event_overrides_reach_the_detector(self) -> None:
        response = self.post({"sound_events": "true", "aed_smooth_s": "0.4", "aed_top_k": "3"})
        self.assertEqual(response.status_code, 200, response.text)
        overrides = self.transcriber.calls[0][1]["aed_overrides"]
        self.assertEqual(overrides["smooth_s"], 0.4)
        self.assertEqual(overrides["top_k"], 3)
        self.assertIsNone(overrides["min_score"])

    def test_text_response_format(self) -> None:
        response = self.post({"response_format": "text"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "привіт")

    def test_full_lane_answers_503_before_the_file_is_stored(self) -> None:
        self.jobs.room = False  # nothing could take it
        hold = self.app_module.app.state.admission.reserve()
        try:
            response = self.post()
        finally:
            hold.release()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "30")
        self.assertEqual(self.transcriber.calls, [])
        self.assertEqual(self.spooled(), [])

    def test_explicit_interactive_request_is_turned_away_even_with_batch_room(self) -> None:
        hold = self.app_module.app.state.admission.reserve()
        try:
            response = self.post({"separate": "false"})
        finally:
            hold.release()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.spooled(), [])

    def test_separate_after_the_file_still_reaches_the_batch_lane(self) -> None:
        hold = self.app_module.app.state.admission.reserve()
        try:
            response = self.client.post(
                "/v1/audio/transcriptions",
                content=multipart([("file", "clip.wav", b"RIFFdata"), ("separate", None, b"1")]),
                headers={"Content-Type": "multipart/form-data; boundary=b0undary"},
            )
        finally:
            hold.release()
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(self.jobs.submitted[0][:2], (b"RIFFdata", "clip.wav"))

    def test_full_batch_lane_answers_503_for_a_job(self) -> None:
        self.jobs.room = False
        response = self.post({"separate": "true"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.jobs.submitted, [])

    def test_upload_cap_is_413(self) -> None:
        with mock.patch.object(self.app_module, "_MAX_UPLOAD_BYTES", 1024):
            response = self.post(payload=b"x" * 4096)
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.spooled(), [])
        self.assertEqual(self.app_module.app.state.admission.held, 0)

    def test_validation_errors_keep_fastapi_shapes(self) -> None:
        missing = self.client.post("/v1/audio/transcriptions", data={"language": "uk"})
        self.assertIn(missing.status_code, (400, 422))
        no_file = self.client.post(
            "/v1/audio/transcriptions",
            content=multipart([("language", None, b"uk")]),
            headers={"Content-Type": "multipart/form-data; boundary=b0undary"},
        )
        self.assertEqual(no_file.status_code, 422)
        self.assertEqual(no_file.json()["detail"][0]["loc"], ["body", "file"])
        bad_float = self.post({"temperature": "warm"})
        self.assertEqual(bad_float.status_code, 422)
        self.assertEqual(bad_float.json()["detail"][0]["loc"], ["body", "temperature"])
        bad_language = self.post({"language": "klingon"})
        self.assertEqual(bad_language.status_code, 400)
        self.assertEqual(self.spooled(), [])
        self.assertEqual(self.app_module.app.state.admission.held, 0)

    def test_embed_needs_speakers_enabled(self) -> None:
        response = self.post({"speakers": '{"a": [[0, 1]]}'}, path="/v1/speakers/embed")
        self.assertEqual(response.status_code, 503)

    def test_embed_runs_through_the_same_line(self) -> None:
        enabled = replace(self.cfg, diarization_enabled=True)
        with mock.patch.object(self.app_module, "cfg", enabled):
            ok = self.post(
                {"speakers": '{"a": [[0, 1]]}', "min_speech_s": "1"}, path="/v1/speakers/embed"
            )
            bad = self.post({"speakers": "nope"}, path="/v1/speakers/embed")
            hold = self.app_module.app.state.admission.reserve()
            try:
                busy = self.post({"speakers": '{"a": [[0, 1]]}'}, path="/v1/speakers/embed")
            finally:
                hold.release()
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(ok.json()["speakers"][0]["id"], "a")
        self.assertEqual(self.transcriber.calls[0][1]["min_speech_s"], 1.0)
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(busy.status_code, 503)
        self.assertEqual(self.spooled(), [])

    def test_health_reports_the_line(self) -> None:
        requests = self.client.get("/health").json()["requests"]
        self.assertEqual(
            requests,
            {"in_flight": 0, "queued": 0, "uploading": 0, "max": 1, "queue_max": 0},
        )

    def test_openapi_describes_the_multipart_body(self) -> None:
        schema = self.client.get("/openapi.json").json()
        body = schema["paths"]["/v1/audio/transcriptions"]["post"]["requestBody"]
        props = body["content"]["multipart/form-data"]["schema"]["properties"]
        self.assertIn("file", props)
        self.assertIn("separate", props)


if __name__ == "__main__":
    unittest.main()
