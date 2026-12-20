# SPDX-License-Identifier: Apache-2.0
"""Inert stub of the sm_80 fork's kernel-call capture (vllm_sm80/capture.py).

The port carries no capture machinery: every reader sees ``active = False``
and the record API never produces data. Replaced by the full module only if
kernel-call capture is ever needed on this tree.
"""

FAMILIES = ("dense", "moe", "attn", "mhc", "hybrid")

active = False


class Record:
    def put(self, **_):
        return self

    def done(self):
        return None


class _Config:
    def __init__(self):
        self.families = ()


def config() -> _Config:
    return _Config()


def captures(family: str) -> bool:
    return False


def set_step(*_, **__):
    return None


def begin(*_, **__):
    return None
