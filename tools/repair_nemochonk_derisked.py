"""Repair the Concise Derisked GSQ-RCO-IQ3_XXS GGUF on a new copy.

Usage: python3 tools/repair_nemochonk_derisked.py INPUT.gguf OUTPUT.gguf
Requires GNU cp. On Btrfs a reflink shares all untouched weights.
"""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile

# This export and Preview have identical headers. Check the actual projection
# bytes too, so we never transpose Preview or an already corrected export.
HEADER_SHA256 = "90d18eed6d24df2545e6a3fd5521c315c643facb9ac88b6f710774057d9aba54"
KV_SHA256 = "491f9f4e63105097ee8ffe5364a446410c6e06e39d203d3e3eefb6a224e7ee60"
DIRECTORY = 19_177_692
DATA = 19_261_536


def projections(f):
    header = f.read(DATA)
    if os.fstat(f.fileno()).st_size != 40_566_768_128 or hashlib.sha256(header).hexdigest() != HEADER_SHA256:
        raise ValueError("Unexpected GGUF size or header")
    f.seek(DIRECTORY)
    for _ in range(struct.unpack_from("<Q", header, 8)[0]):
        size, = struct.unpack("<Q", f.read(8))
        name = f.read(size).decode()
        rank, = struct.unpack("<I", f.read(4))
        cols, rows, *_ = struct.unpack(f"<{rank}Q", f.read(8 * rank))
        dtype, offset = struct.unpack("<IQ", f.read(12))
        if name.endswith((".attn_k.weight", ".attn_v.weight")) and rows in (9216, 4608):
            if dtype != 8 or cols != 3072:
                raise ValueError(f"Unexpected Q8_0 layout in {name}")
            yield DATA + offset, rows * (cols // 32) * 34


def reorder(data):
    # Delta layers store [24 heads, 3 groups, 128 K or 64 V rows].
    # The convolution and recurrent kernels consume [group, head, row].
    block = len(data) // (24 * 3)
    view = memoryview(data)
    for group in range(3):
        for head in range(24):
            start = (head * 3 + group) * block
            yield view[start:start + block]


def repair(source, output):
    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as f:
        spans = list(projections(f))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        copy = Path(tmp) / "model"
        subprocess.run(["cp", "--reflink=auto", "--", source, copy], check=True)
        digest = hashlib.sha256()
        with copy.open("r+b") as f:
            for offset, size in spans:
                f.seek(offset)
                data = f.read(size)
                digest.update(data)
                f.seek(offset)
                f.writelines(reorder(data))
            if len(spans) != 64 or digest.hexdigest() != KV_SHA256:
                raise ValueError("Unexpected K/V weights. Only the original Derisked export is supported.")
            f.flush()
            os.fsync(f.fileno())
        os.link(copy, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repair(args.source, args.output)
