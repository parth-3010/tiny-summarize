# tiny-summarize

Extractive text summarization from scratch — no dependencies, no API keys, no models to download.

It picks the most informative sentences from a document using **TextRank**, **TF-IDF**, or a **lead** baseline, then optionally removes redundancy with **MMR** (Maximal Marginal Relevance). Selected sentences are always returned in their original order.

## Features

- Three scorers: `textrank` (sentence similarity graph + PageRank), `tfidf` (salient terms), `lead` (first sentences baseline)
- Diversity-aware selection via MMR so near-duplicate sentences are not picked together
- Controls for compression ratio, sentence count, and word budget
- Abbreviation- and decimal-aware sentence splitting
- CLI with plain-text or JSON output, library API, standard library only

## Install

```bash
pip install .
```

Or run it straight from a checkout with no install:

```bash
python -m tiny_summarize summarize notes.md --sentences 3
```

## CLI usage

```bash
# Keep roughly 30% of sentences using TextRank
python -m tiny_summarize summarize article.txt

# Choose a scorer and cap the output
python -m tiny_summarize summarize article.txt --method tfidf --sentences 2

# Limit by word budget instead
python -m tiny_summarize summarize article.txt --words 60 --diversity 0.8

# Read from stdin and emit JSON (scores, indices, counts)
cat article.txt | python -m tiny_summarize summarize - --json
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--ratio` | `0.3` | Fraction of sentences to keep, in `(0, 1]` |
| `--sentences` | — | Hard cap on number of sentences kept |
| `--words` | — | Soft cap on total words kept (always keeps at least one sentence) |
| `--method` | `textrank` | `textrank`, `tfidf`, or `lead` |
| `--diversity` | `0.7` | MMR weight: `1.0` = pure relevance, `0.0` = pure diversity |
| `--json` | off | Emit a JSON object instead of plain text |

## Library usage

```python
from tiny_summarize import summarize

text = (
    "Solar panels convert sunlight into electricity. "
    "Solar panels need sunlight to generate electricity. "
    "Many homes install solar panels for cheap electricity. "
    "Electricity bills rise during summer heat waves. "
    "My neighbour grows tomatoes in a small garden."
)

result = summarize(text, method="textrank", max_sentences=2)
print(result.text)
print(result.indices)  # original sentence positions, ascending
```

`summarize()` returns a `Summary` dataclass with `text`, `sentences`, `indices`, `scores`, `method`, and `total_sentences`.

## How it works

1. **Sentence splitting** normalizes whitespace, protects common abbreviations (`Dr.`, `e.g.`, `p.m.`, …) and decimals, then splits on terminal punctuation.
2. **Scoring**
   - `textrank`: TF-IDF weighted sentence vectors → cosine similarity graph → PageRank-style power iteration.
   - `tfidf`: sum of TF-IDF term weights per sentence.
   - `lead`: positional baseline favoring earlier sentences.
3. **Selection** uses MMR to balance relevance against similarity to already-chosen sentences (`diversity` controls the trade-off).
4. **Output** re-sorts the chosen sentences into document order and optionally enforces a word budget.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
