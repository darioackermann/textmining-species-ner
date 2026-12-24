# Species name recognition in biomedical text: dictionary, LLM and fine-tuned BERT approaches

Code for the Leiden text-mining final assignment (group 45): species-name recognition on **LINNAEUS** (L) and
**Species-800** (S800), in-domain and cross-corpus (L→L, S→S, L→S, S→L). Three families of systems are compared
on the same data, splits and metrics:

| Approach | Systems | Author | Code |
|---|---|---|---|
| Fine-tuned transformers | BERT (`bert-base-cased`), BioBERT (`biobert-base-cased-v1.2`) | Marta Bernardis | `bert/` |
| Dictionary | NCBI-Taxonomy tagger with rules, train-set pruning and a hybrid variant; train-lookup baseline | Dario Ackermann | `src/species_ner/dictionary/`, `scripts/dict_*.py` |
| Prompted LLMs | `gpt-6.1-sol` and `deepseek-v4-pro`, zero-shot and 20-shot | Dario Ackermann | `src/species_ner/llm/`, `scripts/` |

The fine-tuning code is a self-contained script and notebook (`bert/`) with its own dependencies. The dictionary and LLM
code is the `species_ner` package, which also holds the shared data loading and evaluation. All reported dictionary
and LLM test numbers can be recomputed from the saved predictions without any API call.

## Layout

```
src/species_ner/
  data.py          download + parse both corpora -> Sentence(tokens, gold spans)
  spans.py         LLM answer strings -> token spans
  predictions.py   shared prediction format (JSONL of token spans)
  evaluation.py    strict / overlap / canonical P/R/F1, error breakdown, seen / unseen split
  stats.py         sentence-level bootstrap CIs and paired bootstrap
  usage.py         token and cost summary over all LLM runs
  env.py           minimal .env loader (API keys)
  dictionary/      build_ncbi.py (NCBI names), expand.py (plurals, abbreviations, human terms),
                   matcher.py (longest-match tagger, train-lookup), prune.py (train stop list),
                   postprocess.py (span extension: "sp . nov .", ACRONYM-N)
  llm/             prompts.py (P0, P1, P1b, P2), registry.py (models, prices, settings),
                   client.py (OpenAI-compatible and Anthropic clients), parse.py, run.py (cached runs, cost cap)
  cli.py           `species-ner {stats, dict, eval, llm-pilot, usage}`
scripts/           experiment, table and figure scripts (see below)
tests/             unit tests for the species_ner package
bert/              BERT / BioBERT fine-tuning: species_ner_bert.py (script), TMfinal.ipynb (notebook used for the report)
results/           metrics JSON, saved predictions, per-run LLM token/cost summaries
data/              raw corpora and NCBI taxdump (downloaded on first use, not in git)
```

`results/` contents: `dict-*__train=…__test=….json` (dictionary metrics, one file per variant and setting),
`predictions/*.jsonl` (every prediction file, including the LLM runs), `llm/*.json` (token usage, cost and
metrics per LLM run), `*_report.txt` / `*_test.json` / `report_numbers.json` (outputs of the report scripts),
`appendix_*.tex` (LaTeX table rows used in the report). The raw LLM API response cache
(`results/llm_cache/`) is not in git.

## Setup

```
uv sync                       # core package (standard library only) + pytest
uv sync --extra llm           # openai / anthropic SDKs, only needed to run LLMs
uv sync --extra viz           # matplotlib, only needed for the figures
uv run pytest
```

LLM runs read API keys from environment variables or from a git-ignored `.env` file in the project root
(`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`). Never commit this file. The corpora are downloaded from the
Hugging Face hub on first use; the NCBI taxdump (about 90 MB) is downloaded on first dictionary use.

## Conventions

- **Unit:** token spans `(start, end)`, end exclusive, per sentence; sentence ids `<dataset>-<split>-<n>`.
- **Splits:** official train / validation / test of each corpus. All choices were made on validation; test was
  run once per frozen configuration. Post-hoc changes (dictionary v2 and hybrid, prompt P1b) are labelled as such.
- **Predictions:** `results/predictions/<tag>.jsonl`, one `{"id", "spans"}` per line; every system writes this
  format, so one evaluator scores all of them.
- **Metrics:** strict entity-level F1 is the headline. Canonical F1 ignores strain / isolate / serotype tails and
  "sp . nov ."; overlap F1 counts any overlapping span. 95% CIs come from a sentence-level bootstrap.
- **Seen / unseen:** a gold mention (lowercased string) is *seen* if it occurs as a gold mention in the train
  split of the model's source corpus. `eval --full` reports an overlap-aware variant; the report uses the exact-string one.
- **LLM few-shot examples** are drawn from train splits only, never from test.
- **Tokens** are used as given. The LLM sees `" ".join(tokens)`; its answers are mapped back to spans
  whitespace-insensitively.
- Hugging Face loading scripts for the corpora no longer work with current `datasets`, so `data.py` downloads the
  zips and parses the TSVs directly. Sentence counts can differ by one from the Hub card (trailing empty example).

## Usage

```
uv run species-ner stats                                         # corpus statistics
uv run species-ner dict --train linnaeus --test s800             # train-lookup baseline
uv run species-ner eval --pred results/predictions/X.jsonl --test s800 --train linnaeus --full
uv run species-ner llm-pilot --list                              # registered models and prices
uv run species-ner llm-pilot --model gpt-6.1-sol --source linnaeus --target s800 \
    --split test --n 99999 --shots 20 --prompt P1b --max-cost 5   # needs --extra llm and an API key
uv run species-ner usage                                         # token / cost table
```

`llm-pilot` caches every API response, so a repeated run costs nothing, and it stops when `--max-cost` (USD of
new spend) would be exceeded. Prices in `llm/registry.py` were read on 2026-12-20; re-check them before spending money.

## Scripts

Dictionary
- `dict_ladder.py [split]`: ablation ladder of dictionary components (default: validation).
- `dict_final.py`: frozen v1 dictionary configurations on test.
- `dict_revision.py`, `dict_revision2.py`: candidate fixes and combined v2 configurations, validated on validation.
- `dict_final_v2.py`: post-hoc v2 configurations (rules, pruned, hybrid) on test.
- `dict_fair_check.py`: how much of the score depends on corpus-informed engineering.
- `dict_report.py`: dictionary results on test (strict / canonical / overlap, seen / unseen).

LLM
- `ablation_full.py`, `full_report.py`, `prompt_summary.py`: prompt comparison P0 / P1 / P1b / P2 on validation.
- `decide_prompt.py`, `decide_fewshot.py`: the pre-fixed decision rules for choosing the final prompt.
- `llm_test_report.py`: final LLM results on test.
- `dashboard.py`: local read-only dashboard of LLM runs.
- `gateway_identity_check.py`: check of a third-party API gateway; gateway results are not used in the report.

Analysis and report
- `error_analysis.py`, `error_analysis_test.py`: categorised error analysis (validation / test).
- `person_word_diagnostic.py`: recall on person words ("patients", "people", ...) for any prediction file.
- `report_numbers.py`, `report_numbers2.py`, `appendix_tables.py`: recompute all numbers and appendix tables of the report from saved predictions.
- `make_figures.py`, `make_report_figures.py`, `md_to_pdf.py`: figures and PDF helpers (`--extra viz`).

Some scripts reference `configs/` or `report/worklog.md` in comments or write into `report/handover/`; these
local planning files are not part of the repository.

## Fine-tuned BERT / BioBERT (`bert/`)

Token classification (BIO tags, one `SPECIES` type) with `bert-base-cased` and `dmis-lab/biobert-base-cased-v1.2`,
trained on each corpus separately and tested on both, giving 2 models x 2 training corpora x 2 test corpora = 8
experiments (in-domain and cross-corpus).

- **Training:** Hugging Face `Trainer`, learning rate 2e-5, weight decay 0.01, 3 epochs, batch size 8, max length 512
  (long sentences are split into chunks), seed 42. The best epoch on the validation split is kept (selected by F1).
- **Evaluation:** strict entity-level P/R/F1, plus recall on seen and unseen mentions (a mention is seen if its
  lowercased string occurs in the training split of the source corpus). The script checks its exact-span scores against `seqeval`.
- **Data:** the script downloads and parses the corpora itself and writes data statistics (Table 1 of the report).
- **Output:** `metrics.csv` (one row per experiment) in `--output`, plus the data statistics. Models are saved per run.

`TMfinal.ipynb` is the notebook used for the report. It ran on a Google Colab GPU: it installs pinned versions
(`transformers==4.51.3`, `datasets==3.6.0`, `seqeval`, ...), uploads `species_ner_bert.py`, and runs

```
python species_ner_bert.py --stats-only --output results_final                 # data statistics only
python species_ner_bert.py --models bert biobert --output results_final        # all 8 experiments
```

Requirements: `torch`, `transformers`, `datasets`, `accelerate`, `seqeval` (not dependencies of the `species_ner`
package) and a GPU. `--smoke` does a quick one-epoch test. Use an `--output` directory other than `results/`
so the files of the other systems are not overwritten.

The BERT and BioBERT numbers in the report are the contents of `metrics.csv`. Its per-sentence predictions are not
stored in this repository, so BERT / BioBERT cannot be re-scored with `species-ner eval` or compared to the other
systems with the paired bootstrap; the dictionary and LLM results can be.
