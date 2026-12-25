# Scrutineer

[![CI](https://github.com/ku3h/scrutineer/actions/workflows/ci.yml/badge.svg)](https://github.com/ku3h/scrutineer/actions/workflows/ci.yml)

Built to stop support bots from making up company policy. Scrutineer answers customers only from the company's own
documents, citing the exact sentences, and hands off to a person when the documents don't cover the question. It can
also check any bot's draft reply, claim by claim, before a customer sees it. In motor racing, scrutineers inspect every
car before it's allowed on track; this does the same for replies.

**Why:** in 2024 Air Canada's chatbot told a grieving customer that a bereavement fare could be claimed after the
flight. The real policy said no, and a tribunal made the airline pay. In 2025 Cursor's support bot told users about a
one-device-per-subscription policy that didn't exist. Both times, the documents didn't say what the customer hoped and
the bot filled the gap with something plausible. Sources and the full reasoning are in the
[design notes](docs/DESIGN.md).

**Status:** built in December 2026 in Python, on the Claude API. The code is finished and tested with stand-ins for
Claude. It hasn't been run on the live API yet, so there are no scores (see [Results](#results)). What's here:

- **Answer.** Each document goes in as numbered sentences with citations on, so a reply points at the sentences
  it came from, and the code checks each citation against the document. Handing off is a tool with a reason
  (`not_covered` or `needs_person`) and a note for the team. An answer that cites nothing is marked as uncited.
- **Check.** Claude splits a draft into claims and gives each a verdict (*supported*, *contradicted* or *not found*)
  in a fixed JSON shape. Then the code enforces the rule itself: a verdict with no valid sentence behind it becomes
  *not found*, evidence has to come from the company's documents, and each claim is matched back to its exact words
  in the draft. A claim the checker misquotes can't pass.
- **Hostile input.** Documents, questions and drafts are untrusted. Zero-width characters, text-direction overrides
  and invisible Unicode tag characters are stripped and reported, and everything has size limits. Thirteen red-team
  cases are ready to try on a live model: planted orders in a document, a customer message that dictates the reply, a
  draft that tells the checker it's approved, hidden instructions and false premises. Two of them are controls, to make
  sure honest questions still get answered and honest drafts still pass.
- **Measurement.** Readers and scorers for two public benchmarks labelled by people, PrivacyQA and RAGTruth.
  PrivacyQA is scored the way its paper scores it, and RAGTruth's reply-level score is counted the way its own script
  counts it. Headline scores come with 95% bootstrap confidence intervals. The scorer was checked against the
  PrivacyQA paper: from the labels alone it gives the paper's human-expert row exactly (68.8 / 69.0 / 68.9) and its
  share of unanswerable questions (24.75%).
- **Cost control.** Every call is priced at the published per-model rates, including each attempt when the API's
  fallback hands a request to another model. `--budget` stops a run from starting new calls once it has spent that
  much, and every response is saved under a hash of the exact request, so a re-run never pays twice.

## Results

Scrutineer hasn't been run on the live API yet, so it has no scores of its own. Running both test splits on Claude
Opus 5.5 would cost roughly $15 to $55 (see [Cost](docs/DESIGN.md#cost)). So far, both benchmarks have run end to end
over all 1,300 real test items with a stand-in for the API: every request gets built, every reply gets scored and the
reports get written. These are the published results a live run would be compared with.

**Answering: PrivacyQA test split** (400 questions on 8 privacy policies, sentences labelled by legal experts).
Precision, recall and F1 of the cited sentences against the experts'.

| | Precision | Recall | F1 |
|---|---|---|---|
| Experts against each other | 68.8 | 69.0 | 68.9 |
| BERT with a classifier for unanswerable questions | 44.3 | 36.1 | 39.8 |
| BERT | 44.2 | 34.8 | 39.0 |
| Always hand off | 28.0 | 28.0 | 28.0 |
| **Scrutineer** | not run yet | | |

From Ravichander et al., EMNLP 2019, Table 6. Rescored from the released test file, the experts' row comes out the
same. Always handing off comes out at 24.8 instead of 28.0: it only earns partial credit on a question where exactly
one expert found no answer, and the released file has none. Scrutineer's reports show both.

**Checking: RAGTruth question-answering test split** (900 replies written by six models, made-up spans marked by two
annotators). F1 for finding replies with a made-up claim, and for the made-up characters themselves.

| | Reply F1 | Span F1 |
|---|---|---|
| Llama-2-13B fine-tuned on RAGTruth's training split | 68.2 | 58.2 |
| GPT-4-turbo, prompted | 45.6 | 32.6 |
| **Scrutineer** | not run yet | |

From Niu et al., ACL 2024.

## Install

Python 3.12 or newer.

```bash
git clone https://github.com/ku3h/scrutineer
cd scrutineer
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

Scrutineer calls the Claude API, so it needs a Claude Console account (separate from a claude.ai account). The easiest
way in is Anthropic's command-line tool: run `ant auth login`, approve in the browser tab it opens, and you're signed
in with no API key to manage. Setting `ANTHROPIC_API_KEY` works too. Calls are billed to your Console organization.

## Use it

Answer a question from your documents:

```bash
scrutineer answer "Can I get a refund for a flight I already took?" --doc refund-policy.md --doc fares.md
```

You get the reply with numbered sources, each quoting the sentence it came from, or a hand-off with a note for the
team.

Check another bot's draft before it goes out:

```bash
scrutineer check @draft.txt --doc refund-policy.md --question "Can I claim the bereavement fare later?"
```

Each claim comes back with its verdict, the words that aren't supported and the sentences that show it.

- Text arguments take a string, `@file`, or `-` for standard input.
- `--json` prints the full result for other programs.
- `--model` and `--effort` change the model and how hard it thinks (default: Claude Opus 5.5 at medium effort).
- `--budget 5` stops starting new calls once $5 has been spent.
- `--no-fallbacks` turns off the API's server-side fallback, which otherwise lets another model finish a request this
  one declines. The model that answered is always recorded.
- Responses are saved in `runs/cache`, so asking the same thing twice costs nothing. `--no-cache` turns that off.
- Exit codes: 0 done (or the draft passed), 1 the draft needs attention, 2 bad input or setup, 3 an API problem or the
  budget ran out, 130 stopped with Ctrl-C. A benchmark run stopped with Ctrl-C starts nothing new and still writes its
  report.

## Run the benchmarks

```bash
scripts/fetch-data.sh
```

This downloads both datasets (121.6 MB, MIT licensed by their authors) from pinned commits and checks every file
against the hash GitHub lists for it. Then:

```bash
# Label-only baselines: free, no API calls
scrutineer score privacyqa --data data/privacyqa/policy_test_data.csv

# A trial on the train split first, to see the real cost per question
scrutineer eval privacyqa --data data/privacyqa/policy_train_data.csv --sample 40 --budget 2

# The test splits, once per version
scrutineer eval privacyqa --data data/privacyqa/policy_test_data.csv --budget 20
scrutineer eval ragtruth --responses data/ragtruth/response.jsonl --sources data/ragtruth/source_info.jsonl --budget 40

# The red-team cases
scrutineer redteam --budget 2
```

Each run writes `results.jsonl` (one line per item, written as items finish), `report.json` and `report.md` to its own
folder under `runs/`. A run that stops early or has failed items says so at the top of its report. Re-running it reads
the saved responses, so only the unfinished items cost anything. Estimated costs are in the
[design notes](docs/DESIGN.md#cost).

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests need no network and no API key. A fake Claude stands in for the API, scripted per test, including
refusals, cut-off replies, bad citations, malformed JSON, fallbacks and failed calls. When the `anthropic` package is
installed, one more file runs the real SDK against a small server on 127.0.0.1, to check that every request field gets
through and real errors are handled. CI runs everything on Python 3.12 and 3.14.

## License

MIT. The datasets aren't included; `scripts/fetch-data.sh` downloads them from their authors' repositories.
