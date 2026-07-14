# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Hugging Face Hub helpers: push logs, datasets (datagen), and deployment events.

Uses ``HF_TOKEN`` or ``HUGGING_FACE_HUB_TOKEN``. Optional dependency:
``huggingface_hub``.

Deployment / crash JSONL can mirror :mod:`utils.evals` records and share the same
``HF_DEPLOYMENT_REPO`` as automated deployment tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise RuntimeError("Install huggingface_hub: pip install huggingface_hub") from e
    return HfApi(token=_token())


def push_folder_to_repo(
    local_dir: str | os.PathLike[str],
    repo_id: str,
    *,
    path_in_repo: str = ".",
    repo_type: str = "dataset",
    private: bool = True,
    commit_message: str = "sync run artifacts",
) -> str | None:
    """Upload a directory to a Hub repo (dataset or model).

    Creates the repo if it does not exist (when token has permission).
    """
    api = _api()
    from huggingface_hub import create_repo

    token = _token()
    if not token:
        raise RuntimeError("Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN")

    create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True, token=token)
    api.upload_folder(
        folder_path=os.fspath(local_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo,
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_type}s/{repo_id}"


def push_file(
    local_path: str | os.PathLike[str],
    repo_id: str,
    *,
    path_in_repo: str,
    repo_type: str = "dataset",
    private: bool = True,
    commit_message: str = "upload file",
) -> None:
    """Upload a single file."""
    api = _api()
    token = _token()
    if not token:
        raise RuntimeError("Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN")
    from huggingface_hub import create_repo

    create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True, token=token)
    api.upload_file(
        path_or_fileobj=os.fspath(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )


def append_deployment_event_to_hub(
    event: dict[str, Any],
    *,
    repo_id: str | None = None,
    path_in_repo: str = "deployment_events.jsonl",
    repo_type: str = "dataset",
) -> None:
    """Download existing JSONL (if any), append one JSON object, re-upload.

    Suitable for small, low-frequency crash / error lines shared between sim and ROS.
    """
    repo_id = repo_id or os.environ.get("HF_DEPLOYMENT_REPO", "").strip()
    if not repo_id:
        raise RuntimeError("Set HF_DEPLOYMENT_REPO or pass repo_id=")

    api = _api()
    token = _token()
    if not token:
        raise RuntimeError("Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    lines: list[str] = []
    try:
        p = hf_hub_download(
            repo_id=repo_id,
            filename=path_in_repo,
            repo_type=repo_type,
            token=token,
        )
        text = Path(p).read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
    except EntryNotFoundError:
        pass
    except Exception:
        pass

    lines.append(json.dumps(event, separators=(",", ":"), ensure_ascii=False))
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"_hf_deploy_{os.getpid()}.jsonl"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    push_file(
        tmp,
        repo_id,
        path_in_repo=path_in_repo,
        repo_type=repo_type,
        commit_message=f"deployment event: {event.get('kind', 'event')}",
    )
    tmp.unlink(missing_ok=True)


def push_datagen_shard(
    local_glob: str,
    repo_id: str,
    *,
    path_prefix: str = "shards",
    repo_type: str = "dataset",
) -> None:
    """Upload files matching *local_glob* under ``path_prefix/`` in the dataset repo."""
    from glob import glob

    api = _api()
    token = _token()
    if not token:
        raise RuntimeError("Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN")
    from huggingface_hub import create_repo

    create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True, token=token)
    for fp in glob(local_glob):
        name = os.path.basename(fp)
        api.upload_file(
            path_or_fileobj=fp,
            path_in_repo=f"{path_prefix}/{name}",
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=f"datagen shard {name}",
        )
