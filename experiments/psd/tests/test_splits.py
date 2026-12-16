"""The frozen data splits: unchanged on disk and disjoint by content. Skipped where the data is absent."""

import hashlib
import itertools
import json
import os

import pytest

from build_splits import content_key, write
from tasks import DATA, load

with open(os.path.join(os.path.dirname(__file__), "..", "splits.json")) as f:
    FROZEN = json.load(f)

pytestmark = pytest.mark.skipif(not os.path.isdir(DATA), reason="no data on this machine")


@pytest.mark.parametrize("domain", FROZEN)
def test_files_match_the_frozen_hashes(domain):
    for split, digest in FROZEN[domain].items():
        with open(f"{DATA}/{domain}/{split}.jsonl", "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, f"{domain}/{split} changed"


@pytest.mark.parametrize("domain", FROZEN)
def test_splits_share_no_problem(domain):
    keys = {split: {content_key(it) for it in load(domain, split)} for split in FROZEN[domain]}
    for a, b in itertools.combinations(keys, 2):
        assert not keys[a] & keys[b], f"{domain}: {a} and {b} overlap"


def test_sizes_after_exclusions():
    sizes = {domain: {split: len(load(domain, split)) for split in FROZEN[domain]} for domain in FROZEN}
    assert sizes == {
        "countdown3": {"pool": 2000, "selection": 500, "test": 500, "monitor": 500},
        "math": {"pool": 1999, "selection": 500, "test": 500, "monitor": 500},
        "kodcode": {"pool": 1962, "selection": 488, "test": 484, "monitor": 500}}


def test_a_split_file_cannot_be_replaced():
    with pytest.raises(FileExistsError):
        write("math", "pool", [])
