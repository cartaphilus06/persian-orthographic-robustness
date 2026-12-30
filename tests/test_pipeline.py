import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src import metrics
from src.dataset_builder import build_experimental_dataset, build_query_variants
from src.evaluation import evaluate_dataset
from src.inference import load_or_encode, save_embeddings
from src.perturbations import VARIANTS


class PipelineTests(unittest.TestCase):
    def test_alignment(self):
        variants, changed = build_query_variants(["کی‌ک", "آب"])
        self.assertEqual(
            tuple(variants), ("original", "arabic_yeh", "arabic_kaf", "zwnj_to_space")
        )
        self.assertEqual(
            [texts[0] for texts in variants.values()], ["کی‌ک", "کي‌ک", "كی‌ك", "کی ک"]
        )
        self.assertEqual(changed, {key: [0] for key in VARIANTS[1:]})
        variants["arabic_kaf"].reverse()
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            build_experimental_dataset(
                [{"query": "کی‌ک"}, {"query": "آب"}], variants, "relevant"
            )

    def test_ties_and_per_query_baseline(self):
        pos = {"docid": "2", "text": "a"}
        neg = {"docid": "10", "text": "b"}
        row = {"query": "ی", "positive_passages": [pos], "negative_passages": [neg]}
        other = dict(row, query="ي")
        empty = dict(row, positive_passages=[], negative_passages=[pos, neg])
        queries = (["ي", "ی"], torch.tensor([[1.0, 0.0], [0.6, 0.8]]))
        passages = (["a", "b"], torch.tensor([[1.0, 0.0], [0.0, 0.75]]))
        frames, pairs = evaluate_dataset([row, other], [empty], queries, passages)
        self.assertEqual(pairs.iloc[:2].docid.tolist(), ["10", "2"])
        self.assertEqual(pairs.iloc[:2].label.tolist(), [0, 1])
        self.assertAlmostEqual(frames.iloc[0]["ndcg@10"], 1 / math.log2(3))
        self.assertTrue(frames.iloc[1].top1_flip)
        self.assertAlmostEqual(frames.iloc[1]["delta_rr@10"], 0.5)
        self.assertEqual(frames.iloc[5]["delta_rr@10"], 0)
        self.assertTrue(
            frames.iloc[-4:][["rr@10", "recall@5", "ndcg@10"]].isna().all().all()
        )
        self.assertAlmostEqual(frames.iloc[-3].max_score_shift, 0.4)

    def test_cutoffs_and_no_positives(self):
        labels = torch.tensor([[0, 1, 1], [0, 0, 0]])
        for metric in (
            metrics.reciprocal_rank_at_k,
            metrics.recall_at_k,
            metrics.ndcg_at_k,
        ):
            result = metric(labels, k=1)
            self.assertEqual(result[0], 0)
            self.assertTrue(math.isnan(result[1]))
        self.assertEqual(metrics.recall_at_k(labels, 2)[0], 0.5)

    def test_threshold_includes_equality(self):
        stats = metrics.false_positive_analysis(
            np.array([0.1, 0.5]), np.array([0.5, 0.4]), 0.5
        )
        self.assertEqual((stats["new_fp"], stats["removed_fp"]), (1, 1))

    def test_cache_order_and_write_protection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.pt"
            with self.assertRaises(FileNotFoundError):
                load_or_encode(None, ["a", "b"], path, "query", 2)
            save_embeddings(["a", "b"], torch.eye(2), path)
            with self.assertRaises(ValueError):
                load_or_encode(None, ["b", "a"], path, "query", 2)
            with self.assertRaises(FileExistsError):
                save_embeddings(["a", "b"], torch.zeros(2, 2), path)
