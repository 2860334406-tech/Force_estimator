"""Exact archived 139D feature generation from 207D MuJoCo sample records."""
from hashlib import file_digest
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

FEATURE_SHA256 = "288e80732b4d09b1ae6187bfaf352817504ac30ca7962ef39d79e74fe3c0be19"
REFS_SHA256 = "525eeb69b131af6c460d8814d360c6d4d5d29098c12deaa57348e7c7645ba5ca"


class FeaturePipe:
    """Linux CPU preprocessor. Owns a worker; use as a context manager."""

    def __init__(self, asset, references, batch_size, workers=1):
        asset = Path(asset).resolve()
        references = Path(references).resolve()
        for path, expected in ((asset, FEATURE_SHA256), (references, REFS_SHA256)):
            with path.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Not the calibration asset used by this checkpoint: {path.name}")
        if batch_size < 1 or workers < 1:
            raise ValueError("batch_size and workers must be positive")
        self.n = int(batch_size)
        self.temp = TemporaryDirectory(prefix="g1-chest-features-")
        tmp = Path(self.temp.name)
        self.raw = np.memmap(tmp/"raw.bin", dtype=np.float32, mode="w+", shape=(self.n, 4, 207))
        self.out = np.memmap(tmp/"pack.bin", dtype=np.float32, mode="w+", shape=(self.n, 4, 139))
        self.mask = np.memmap(tmp/"mask.bin", dtype=np.uint8, mode="w+", shape=(self.n,))
        worker = Path(__file__).with_name("feature_worker.py")
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(worker), str(asset), str(references), str(tmp), str(self.n), str(workers)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        if self.process.stdout.readline().strip() != "READY":
            self.close()
            raise RuntimeError("Feature worker did not start")

    def step(self, records, valid):
        x = np.asarray(records, dtype=np.float32)
        m = np.asarray(valid, dtype=bool)
        if x.shape != self.raw.shape or m.shape != (self.n,):
            raise ValueError("Expected four raw 207D substeps per lane and a per-lane validity mask")
        if not np.isfinite(x[m]).all():
            raise ValueError("Non-finite raw MuJoCo records")
        self.raw[:] = x
        self.mask[:] = m
        self.process.stdin.write("step\n")
        self.process.stdin.flush()
        if self.process.stdout.readline().strip() != "OK":
            raise RuntimeError("Feature worker stopped")
        return np.array(self.out, copy=True)

    def close(self):
        p = self.process
        if p.poll() is None:
            try:
                p.stdin.write("stop\n")
                p.stdin.flush()
                p.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                p.kill()
                p.wait()
        p.stdin.close()
        p.stdout.close()
        self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
