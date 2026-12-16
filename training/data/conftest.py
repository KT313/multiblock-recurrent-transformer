# Licensed under the Apache License 2.0.
"""
Fixtures shared by the training/data tests.
"""

from pathlib import Path

import pytest

from training.data.tokenizer import Tokenizer


@pytest.fixture(scope="session")
def tokenizer(tiny_tokenizer_dir: Path) -> Tokenizer:
    return Tokenizer(tiny_tokenizer_dir)
