import unittest
from live_evaluation import cases, run

class LiveEvaluationTests(unittest.TestCase):
    def test_unique_cases(self):
        self.assertEqual(len({c[0] for c in cases()}), 30)
    def test_scoring_and_usage(self):
        result = run("anthropic", "mock", 1, lambda *args: ("4", 12, 1))
        self.assertEqual(result.correct.iloc[0], 1)
        self.assertEqual(result.input_tokens.iloc[0], 12)
    def test_failure_is_counted(self):
        def fail(*args):
            raise TimeoutError()
        result = run("anthropic", "mock", 1, fail)
        self.assertEqual(result.correct.iloc[0], 0)
        self.assertEqual(result.error.iloc[0], "TimeoutError")
