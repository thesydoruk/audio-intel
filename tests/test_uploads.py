"""Streaming multipart parsing: one write to disk, the hook before the file, the caps."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.server.uploads import (  # noqa: E402
    check_content_length,
    clear_spool_dir,
    parse_flag,
    receive_upload,
)
from fastapi import HTTPException  # noqa: E402

BOUNDARY = "testboundary123"
CONTENT_TYPE = f"multipart/form-data; boundary={BOUNDARY}"


def multipart(parts: list[tuple[str, str | None, bytes]]) -> bytes:
    """``(name, filename or None, payload)`` parts in the given order."""
    out = b""
    for name, filename, payload in parts:
        disposition = f'form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        out += f"--{BOUNDARY}\r\nContent-Disposition: {disposition}\r\n".encode()
        if filename is not None:
            out += b"Content-Type: application/octet-stream\r\n"
        out += b"\r\n" + payload + b"\r\n"
    return out + f"--{BOUNDARY}--\r\n".encode()


async def chunks(body: bytes, size: int):
    for i in range(0, len(body), size):
        yield body[i : i + size]


class ReceiveUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spool = Path(self.tmp.name)

    def receive(self, body: bytes, *, chunk: int = 7, max_bytes: int = 0, hook=None, ctype=None):
        return asyncio.run(
            receive_upload(
                chunks(body, chunk),
                ctype or CONTENT_TYPE,
                file_field="file",
                spool_dir=self.spool,
                max_bytes=max_bytes,
                on_file_start=hook,
            )
        )

    def test_fields_and_file_in_one_pass(self) -> None:
        payload = bytes(range(256)) * 9000  # > 2 MiB, spans several write blocks
        seen: list[dict] = []
        body = multipart(
            [
                ("language", None, b"uk"),
                ("file", "clip.wav", payload),
                ("separate", None, b"true"),
            ]
        )
        upload = self.receive(body, chunk=65536, hook=seen.append)
        self.assertEqual(upload.fields, {"language": "uk", "separate": "true"})
        self.assertEqual(seen, [{"language": "uk"}])  # only what came before the file
        self.assertEqual(upload.filename, "clip.wav")
        self.assertEqual(upload.size, len(payload))
        self.assertTrue(upload.path.endswith(".wav"))
        self.assertEqual(Path(upload.path).read_bytes(), payload)
        self.assertEqual([p.name for p in self.spool.iterdir()], [Path(upload.path).name])
        upload.discard()
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_tiny_chunks_split_every_boundary(self) -> None:
        body = multipart([("file", "a.mp3", b"\r\n--x\r\nabc"), ("align", None, b"1")])
        upload = self.receive(body, chunk=1)
        self.assertEqual(Path(upload.path).read_bytes(), b"\r\n--x\r\nabc")
        self.assertEqual(upload.fields, {"align": "1"})
        upload.discard()

    def test_hook_rejection_stores_nothing(self) -> None:
        def reject(_fields):
            raise HTTPException(503, "full")

        body = multipart([("file", "a.wav", b"x" * 100_000)])
        with self.assertRaises(HTTPException) as ctx:
            self.receive(body, hook=reject)
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_too_large_is_413_and_removes_the_partial_file(self) -> None:
        body = multipart([("file", "a.wav", b"x" * 5000)])
        with self.assertRaises(HTTPException) as ctx:
            self.receive(body, max_bytes=4096)
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_no_file_and_other_file_parts(self) -> None:
        body = multipart([("other", "b.txt", b"ignored"), ("model", None, b"whisper-1")])
        upload = self.receive(body)
        self.assertIsNone(upload.path)
        self.assertEqual(upload.fields, {"model": "whisper-1"})
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_two_file_parts_are_refused(self) -> None:
        body = multipart([("file", "a.wav", b"1"), ("file", "b.wav", b"2")])
        with self.assertRaises(HTTPException) as ctx:
            self.receive(body)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_not_multipart_is_400(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            self.receive(b"a=1", ctype="application/x-www-form-urlencoded")
        self.assertEqual(ctx.exception.status_code, 400)


class HelperTests(unittest.TestCase):
    def test_parse_flag(self) -> None:
        for raw in ("true", "1", "Yes", " on "):
            self.assertIs(parse_flag(raw), True)
        for raw in ("false", "0", "off", ""):
            self.assertIs(parse_flag(raw), False)
        self.assertIsNone(parse_flag(None))
        self.assertIsNone(parse_flag("maybe"))

    def test_content_length_precheck(self) -> None:
        mib = 1024 * 1024
        check_content_length({"content-length": str(mib)}, 2 * mib)
        check_content_length({"content-length": str(100 * mib)}, 0)  # 0 = no cap
        check_content_length({}, mib)
        with self.assertRaises(HTTPException) as ctx:
            check_content_length({"content-length": str(3 * mib)}, 2 * mib)
        self.assertEqual(ctx.exception.status_code, 413)

    def test_clear_spool_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "uploads"
            self.assertEqual(clear_spool_dir(root), 0)
            (root / "left.wav").write_bytes(b"x")
            self.assertEqual(clear_spool_dir(root), 1)
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
