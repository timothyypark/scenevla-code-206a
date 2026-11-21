"""Download pinned public caption weights in bounded ranges and verify their hash."""

import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
EXPECTED_SHA256 = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
SIZE = 4255140312
CHUNK = 16 * 1024**2


def main() -> None:
    destination = ROOT / "external/qwen3_vl_2b"
    parts = destination / ".range_parts"
    parts.mkdir(parents=True, exist_ok=True)
    model = destination / "model.safetensors"
    if model.exists():
        with model.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == EXPECTED_SHA256
        assert (
            json.loads((destination / "SOURCE.json").read_text())["revision"]
            == REVISION
        )
        print("MODEL_READY", EXPECTED_SHA256)
        return
    url = f"https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/resolve/{REVISION}/model.safetensors"

    def download(index: int) -> Path:
        start, end = index * CHUNK, min(SIZE, (index + 1) * CHUNK) - 1
        path = parts / f"{index:05d}.chunk"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(3):
            try:
                with requests.get(
                    url
                    + f"?download=true&part={index}&attempt={attempt}&nonce={time.time_ns()}",
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=(30, 30),
                ) as response:
                    assert response.status_code == 206, (
                        f"HTTP {response.status_code} for part {index}"
                    )
                    assert (
                        response.headers["Content-Range"]
                        == f"bytes {start}-{end}/{SIZE}"
                    )
                    with path.with_suffix(".tmp").open("wb") as stream:
                        for content in response.iter_content(1024 * 1024):
                            stream.write(content)
                assert path.with_suffix(".tmp").stat().st_size == end - start + 1
                path.with_suffix(".tmp").replace(path)
                return path
            except (requests.RequestException, AssertionError):
                if attempt == 2:
                    raise
                time.sleep(2)
        assert False, "Download attempts exhausted"

    count = (SIZE + CHUNK - 1) // CHUNK
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download, i) for i in range(count)]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 16 == 0 or completed == count:
                print("MODEL_PARTS", completed, count, flush=True)
    temporary = destination / "model.safetensors.tmp"
    with temporary.open("wb") as target:
        for index in range(count):
            with (parts / f"{index:05d}.chunk").open("rb") as source:
                shutil.copyfileobj(source, target, 1024 * 1024)
    with temporary.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    assert fingerprint == EXPECTED_SHA256, "Public model checksum mismatch"
    temporary.replace(destination / "model.safetensors")
    (destination / "SOURCE.json").write_text(
        json.dumps(
            {
                "repository": "Qwen/Qwen3-VL-2B-Instruct",
                "revision": REVISION,
                "model_sha256": fingerprint,
                "bytes": SIZE,
            },
            indent=2,
        )
        + "\n"
    )
    for index in range(count):
        (parts / f"{index:05d}.chunk").unlink()
    parts.rmdir()
    print("MODEL_READY", fingerprint, flush=True)


if __name__ == "__main__":
    main()
