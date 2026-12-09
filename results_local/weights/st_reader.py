"""Read safetensors tensors (or row ranges) with plain file reads, no memory map.

On Windows, safetensors maps files copy-on-write, which reserves commit charge for the whole file; a 4.5 GB
checkpoint then fails with "The paging file is too small" (os error 1455) on a machine with little free RAM.
This reader parses the header and reads only the requested bytes.
"""
import json
import struct

import numpy as np
import torch

DTYPES = {"BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2), "F32": (torch.float32, 4), "I64": (torch.int64, 8)}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.meta = json.loads(self.f.read(n))
        self.meta.pop("__metadata__", None)
        self.base = 8 + n

    def keys(self):
        return self.meta.keys()

    def shape(self, k):
        return self.meta[k]["shape"]

    def rows(self, k, a, b):
        m = self.meta[k]
        dt, size = DTYPES[m["dtype"]]
        shape = m["shape"]
        row = int(np.prod(shape[1:], dtype=np.int64)) * size
        self.f.seek(self.base + m["data_offsets"][0] + a * row)
        buf = bytearray(self.f.read((b - a) * row))
        return torch.frombuffer(buf, dtype=dt).reshape(b - a, *shape[1:])

    def get_tensor(self, k):
        return self.rows(k, 0, self.shape(k)[0])


def open_weights(folder):
    """{tensor name: Reader} over every *.safetensors file in folder (same interface as ordering.open_weights)."""
    index = {}
    for f in sorted(folder.glob("*.safetensors")):
        r = Reader(f)
        index.update({k: r for k in r.keys()})
    return index
