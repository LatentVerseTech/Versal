# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from .interleave_datasets.verse_dataset import VerseIterableDataset

DATASET_REGISTRY = {
    "verse_dataset": VerseIterableDataset,
}

# Dataset locations are supplied via user YAML inventory files (dataset_list_file).
DATASET_INFO = {}
