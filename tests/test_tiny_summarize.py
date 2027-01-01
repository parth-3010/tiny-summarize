import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_summarize import summarize
from tiny_summarize.text import content_tokens, split_sentences, tokenize


def run_cli(*args, stdin_text=None):
    return subprocess.run(
        [sys.executable, "-m", "tiny_summarize", *args],
        cwd=ROOT,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


TEN_SENTENCES = " ".join(f"Sentence number {i} talks about topic{i}." for i in range(1, 11))


class TextTests(unittest.TestCase):
    def test_split_basic_punctuation(self):
        self.assertEqual(
            split_sentences("Cats sleep. Do dogs sleep? Yes! They do."),
            ["Cats sleep.", "Do dogs sleep?", "Yes!", "They do."],
        )

    def test_split_protects_abbreviations_and_decimals(self):
        sentences = split_sentences("Dr. Smith paid 3.14 dollars. He left at 5 p.m.")
        self.assertEqual(len(sentences), 2)
        self.assertEqual(sentences[0], "Dr. Smith paid 3.14 dollars.")
        self.assertEqual(sentences[1], "He left at 5 p.m.")

    def test_split_trims_newlines_and_handles_missing_period(self):
        self.assertEqual(
            split_sentences("  First line\nsecond line.   Third line  "),
            ["First line second line.", "Third line"],
        )

    def test_tokenize_lowercases_and_drops_possessive(self):
        self.assertEqual(tokenize("Parth's Notes, 2027!"), ["parth", "notes", "2027"])

    def test_content_tokens_filters_stopwords_but_keeps_digits(self):
        self.assertEqual(
            content_tokens("The 3 cats are on the 2 mats."),
            ["3", "cats", "2", "mats"],
        )

    def test_content_tokens_accepts_extra_stopwords(self):
        self.assertEqual(
            content_tokens("Alpha beta gamma", frozenset({"alpha"})),
            ["beta", "gamma"],
        )


class SummarizeTests(unittest.TestCase):
    def test_empty_text_returns_empty_summary(self):
        result = summarize("   \n\t ")
        self.assertEqual(result.text, "")
        self.assertEqual(result.sentences, [])
        self.assertEqual(result.total_sentences, 0)

    def test_lead_method_keeps_first_sentences(self):
        result = summarize(TEN_SENTENCES, method="lead", max_sentences=2)
        self.assertEqual(result.indices, [0, 1])
        self.assertTrue(result.text.startswith("Sentence number 1"))
        self.assertEqual(result.total_sentences, 10)

    def test_default_ratio_rounds_to_nearest_sentence_count(self):
        six = " ".join(f"Point {i} covers topic {i}." for i in range(1, 7))
        self.assertEqual(len(summarize(six, method="lead").sentences), 2)  # round(1.8)
        self.assertEqual(len(summarize(TEN_SENTENCES, method="lead").sentences), 3)  # round(3.0)

    def test_max_sentences_caps_output(self):
        result = summarize(TEN_SENTENCES, method="lead", max_sentences=4)
        self.assertEqual(len(result.sentences), 4)
        self.assertEqual(result.indices, [0, 1, 2, 3])

    def test_tfidf_prefers_salient_sentence(self):
        text = (
            "Bananas are yellow. "
            "The weather is nice today. "
            "Potassium rich bananas help athletes recover after training. "
            "I like chairs."
        )
        result = summarize(text, method="tfidf", max_sentences=1)
        self.assertEqual(result.indices, [2])
        self.assertIn("Potassium rich bananas", result.text)

    def test_textrank_ignores_unrelated_sentence(self):
        text = (
            "Solar panels convert sunlight into electricity. "
            "Solar panels need sunlight to generate electricity. "
            "Many homes install solar panels for cheap electricity. "
            "Electricity bills rise during summer heat waves. "
            "My neighbour grows tomatoes in a small garden."
        )
        result = summarize(text, method="textrank", max_sentences=1)
        self.assertNotEqual(result.indices, [4])
        self.assertEqual(len(result.sentences), 1)
        self.assertTrue("solar" in result.text.lower() or "electricity" in result.text.lower())

    def test_textrank_returns_sentences_in_document_order(self):
        text = (
            "Solar panels convert sunlight into electricity. "
            "My neighbour grows tomatoes in a small garden. "
            "Chefs prepare fresh pasta every morning. "
            "Solar panels need sunlight to generate electricity."
        )
        result = summarize(text, method="textrank", max_sentences=2)
        self.assertEqual(result.indices, sorted(result.indices))
        self.assertEqual(result.text, " ".join(result.sentences))
        self.assertEqual(len(result.sentences), 2)

    def test_max_words_budget_keeps_fitting_sentences(self):
        text = (
            "Alpha beta gamma delta. "
            "Epsilon zeta eta theta. "
            "Iota kappa lambda mu. "
            "Nu xi omicron pi."
        )
        result = summarize(text, method="lead", max_sentences=3, max_words=8)
        self.assertEqual(len(result.sentences), 2)
        self.assertEqual(result.indices, [0, 1])
        self.assertEqual(len(result.text.split()), 8)

    def test_max_words_always_keeps_at_least_one_sentence(self):
        text = "One two three four five six seven. Another sentence here."
        result = summarize(text, method="lead", max_sentences=2, max_words=1)
        self.assertEqual(len(result.sentences), 1)
        self.assertEqual(result.indices, [0])

    def test_mmr_diversity_controls_redundancy(self):
        text = (
            "Solar panels convert sunlight into electricity. "
            "Solar panels convert sunlight into electricity. "
            "Chefs prepare fresh pasta every morning. "
            "Mountains attract hikers during autumn."
        )
        greedy = summarize(text, method="textrank", max_sentences=2, diversity=1.0)
        diverse = summarize(text, method="textrank", max_sentences=2, diversity=0.0)
        self.assertEqual(greedy.indices, [0, 1])
        self.assertEqual(diverse.indices, [0, 2])

    def test_short_texts_are_returned_whole(self):
        result = summarize("First sentence. Second sentence.", method="textrank")
        self.assertEqual(result.indices, [0, 1])
        self.assertEqual(result.text, "First sentence. Second sentence.")

    def test_scores_align_with_indices(self):
        result = summarize(TEN_SENTENCES, method="tfidf", max_sentences=3)
        self.assertEqual(len(result.scores), len(result.indices))
        self.assertTrue(all(0.0 <= score <= 1.0 for score in result.scores))

    def test_invalid_arguments_raise_value_error(self):
        text = "One sentence. Two sentence."
        cases = [
            {"ratio": 0.0},
            {"ratio": 1.5},
            {"method": "bogus"},
            {"max_words": 0},
            {"max_sentences": 0},
            {"max_sentences": True},
            {"diversity": 1.2},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    summarize(text, **kwargs)


class CliTests(unittest.TestCase):
    def test_cli_summarizes_file_as_plain_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.txt"
            path.write_text(TEN_SENTENCES, encoding="utf-8")
            proc = run_cli("summarize", str(path), "--sentences", "2", "--method", "lead")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "Sentence number 1 talks about topic1. Sentence number 2 talks about topic2.")

    def test_cli_reads_stdin_with_json_output(self):
        proc = run_cli("summarize", "-", "--ratio", "1.0", "--json", stdin_text=TEN_SENTENCES)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["total_sentences"], 10)
        self.assertEqual(payload["kept_sentences"], len(payload["sentences"]))
        self.assertEqual(payload["kept_sentences"], 10)
        self.assertEqual(payload["method"], "textrank")
        self.assertEqual(payload["indices"], list(range(10)))

    def test_cli_missing_file_exits_with_error(self):
        proc = run_cli("summarize", str(ROOT / "does-not-exist.txt"))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("cannot read", proc.stderr)

    def test_cli_rejects_bad_numeric_options(self):
        proc = run_cli("summarize", "-", "--ratio", "2.0", stdin_text=TEN_SENTENCES)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ratio", proc.stderr)


if __name__ == "__main__":
    unittest.main()
