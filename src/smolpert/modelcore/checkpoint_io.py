from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import Any

import torch
from fsspec.core import url_to_fs
from fsspec.implementations.local import LocalFileSystem
from lightning.pytorch.plugins.io import TorchCheckpointIO


class AtomicLocalCheckpointIO(TorchCheckpointIO):
    """Save local checkpoints through a same-directory temporary file."""

    def save_checkpoint(
        self,
        checkpoint: dict[str, Any],
        path: str | Path,
        storage_options: Any = None,
    ) -> None:
        if storage_options is not None:
            return super().save_checkpoint(checkpoint, path, storage_options)

        filesystem, local_path = url_to_fs(path)
        if not isinstance(filesystem, LocalFileSystem):
            return super().save_checkpoint(checkpoint, path)

        destination = os.fspath(local_path)
        directory = os.path.dirname(destination) or "."
        os.makedirs(directory, exist_ok=True)
        try:
            existing = os.stat(destination, follow_symlinks=False)
        except FileNotFoundError:
            mode = None
        else:
            mode = stat.S_IMODE(existing.st_mode) if stat.S_ISREG(existing.st_mode) else None

        fd, temporary_path = tempfile.mkstemp(
            prefix=".checkpoint-", suffix=".tmp", dir=directory
        )
        try:
            if mode is not None:
                os.fchmod(fd, mode)
            with os.fdopen(fd, "wb") as stream:
                fd = -1
                torch.save(checkpoint, stream)
                stream.flush()
                os.fsync(stream.fileno())

            os.replace(temporary_path, destination)
            directory_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if fd != -1:
                os.close(fd)
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
