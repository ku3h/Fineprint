import unittest

from scrutineer.metrics import (
    PRF,
    UNANSWERABLE_RULES,
    Counts,
    best_match,
    bootstrap_ci,
    confusion,
    expert_agreement,
    macro_prf,
    mean_prf,
    merge_spans,
    pooled_span_prf,
    score_against_experts,
    set_prf,
    span_counts,
)

A, AB, NONE = frozenset("a"), frozenset("ab"), frozenset()


class SetScoreTest(unittest.TestCase):
    def assertPRF(self, got, p, r, f1):
        self.assertAlmostEqual(got.precision, p)
        self.assertAlmostEqual(got.recall, r)
        self.assertAlmostEqual(got.f1, f1)

    def test_set_overlap(self):
        self.assertPRF(set_prf(AB, frozenset("bc")), 0.5, 0.5, 0.5)
        self.assertPRF(set_prf(frozenset("abcd"), A), 0.25, 1.0, 0.4)
        self.assertPRF(set_prf(A, frozenset("b")), 0, 0, 0)

    def test_empty_sets(self):
        self.assertPRF(set_prf(NONE, NONE), 1, 1, 1)
        self.assertPRF(set_prf(A, NONE), 0, 0, 0)
        self.assertPRF(set_prf(NONE, A), 0, 0, 0)

    def test_best_match_takes_the_first_of_tied_experts(self):
        # {a,b} vs {a}: p=1/2 r=1, and vs {a,b,c,d}: p=1 r=1/2; both have F1 2/3, so the order decides (as in the paper)
        self.assertPRF(best_match(AB, [A, frozenset("abcd")]), 0.5, 1.0, 2 / 3)
        self.assertPRF(best_match(AB, [frozenset("abcd"), A]), 1.0, 0.5, 2 / 3)
        # {a,b} vs {a,b,c}: p=1 r=2/3, F1 4/5, beats {a} outright
        self.assertPRF(best_match(AB, [A, frozenset("abc")]), 1.0, 2 / 3, 0.8)
        with self.assertRaises(ValueError):
            best_match(A, [])

    def test_leave_one_out_by_hand(self):
        refs = [A, AB, NONE]
        # leaving out {a}: best is {a,b} (p=1, r=1/2, F1=2/3); leaving out either other: {a} matches exactly
        self.assertPRF(score_against_experts(A, refs), 1.0, (0.5 + 1 + 1) / 3, (2 / 3 + 1 + 1) / 3)
        # predicting nothing matches whenever the subset still holds the expert who found nothing
        self.assertPRF(score_against_experts(NONE, refs), 2 / 3, 2 / 3, 2 / 3)

    def test_single_reference_is_plain_overlap(self):
        self.assertPRF(score_against_experts(A, [AB]), 1.0, 0.5, 2 / 3)

    def test_expert_agreement_by_hand(self):
        # {a} vs others -> 2/3, {a,b} vs others -> 2/3 (against {a}), {} vs others -> 0
        self.assertPRF(expert_agreement([A, AB, NONE]), (1 + 0.5 + 0) / 3, (0.5 + 1 + 0) / 3, (2 / 3 + 2 / 3 + 0) / 3)
        self.assertPRF(expert_agreement([A, A]), 1, 1, 1)
        self.assertIsNone(expert_agreement([A]))

    def test_mean(self):
        self.assertEqual(mean_prf([PRF(1, 0, 0), PRF(0, 1, 1)]), PRF(0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            mean_prf([])

    def test_macro_takes_f1_from_the_averages(self):
        # P 0.75, R 0.5: F1 is their harmonic mean, 0.6, not the mean of the items' F1s (1/3)
        self.assertPRF(macro_prf([PRF(1, 0, 0), PRF(0.5, 1, 2 / 3)]), 0.75, 0.5, 0.6)
        with self.assertRaises(ValueError):
            macro_prf([])

    def test_unanswerable_rules(self):
        refs = [NONE, NONE, A]
        self.assertTrue(UNANSWERABLE_RULES["majority"](refs))
        self.assertFalse(UNANSWERABLE_RULES["all"](refs))
        self.assertTrue(UNANSWERABLE_RULES["any"](refs))
        self.assertFalse(UNANSWERABLE_RULES["majority"]([NONE, A]))  # a tie is not a majority
        self.assertTrue(UNANSWERABLE_RULES["all"]([NONE]))


class ClassificationTest(unittest.TestCase):
    def test_confusion_by_hand(self):
        counts = confusion([True, True, False, False, True], [True, False, True, False, True])
        self.assertEqual(counts, Counts(tp=2, fp=1, fn=1, tn=1))
        self.assertAlmostEqual(counts.prf().f1, 2 / 3)
        self.assertAlmostEqual(counts.accuracy, 0.6)

    def test_no_positive_predictions_scores_zero(self):
        self.assertEqual(confusion([True, False], [False, False]).prf(), PRF(0.0, 0.0, 0.0))
        self.assertEqual(Counts().accuracy, 0.0)
        with self.assertRaises(ValueError):
            confusion([True], [])


class SpanTest(unittest.TestCase):
    def test_merge_clips_and_joins(self):
        spans = [(5, 10), (8, 12), (20, 25), (25, 30), (-3, 2), (40, 100), (60, 70), (9, 9), (7, 3)]
        self.assertEqual(merge_spans(spans, 50), [(0, 2), (5, 12), (20, 30), (40, 50)])

    def test_overlap_counts_each_character_once(self):
        self.assertEqual(span_counts([(0, 10), (5, 10)], [(5, 15)], 100), (5, 10, 10))
        # overlaps with (1, 9): 1 char from (0, 2), 2 from (4, 6), 1 from (8, 10)
        self.assertEqual(span_counts([(0, 2), (4, 6), (8, 10)], [(1, 9)], 10), (4, 6, 8))
        self.assertEqual(span_counts([], [(0, 4)], 10), (0, 0, 4))

    def test_pooled_by_hand(self):
        got = pooled_span_prf([(5, 10, 10), (0, 0, 4)])
        self.assertAlmostEqual(got.precision, 0.5)
        self.assertAlmostEqual(got.recall, 5 / 14)
        self.assertAlmostEqual(got.f1, 5 / 12)
        self.assertEqual(pooled_span_prf([]), PRF(0.0, 0.0, 0.0))


class BootstrapTest(unittest.TestCase):
    mean = staticmethod(lambda xs: sum(xs) / len(xs))

    def test_constant_data_has_no_spread(self):
        self.assertEqual(bootstrap_ci([0.7] * 30, self.mean), (0.7, 0.7))

    def test_interval_brackets_the_estimate_and_repeats_exactly(self):
        data = [0.0, 1.0] * 50
        lo, hi = bootstrap_ci(data, self.mean)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertGreaterEqual(lo, 0.3)
        self.assertLessEqual(hi, 0.7)
        self.assertEqual((lo, hi), bootstrap_ci(data, self.mean))

    def test_empty(self):
        with self.assertRaises(ValueError):
            bootstrap_ci([], self.mean)


if __name__ == "__main__":
    unittest.main()
