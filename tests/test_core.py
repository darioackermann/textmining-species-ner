from species_ner.data import bio_to_spans, parse_conll
from species_ner.dictionary import DictionaryTagger
from species_ner.evaluation import evaluate
from species_ner.llm.parse import parse_mentions
from species_ner.spans import mentions_to_spans

CONLL = "Methanoregula\tB\nformicica\tI\nsp\tO\n.\tO\n\nyeast\tB-Species\ngrows\tO\n"


def test_bio_to_spans():
    assert bio_to_spans(["B", "I", "O", "B", "I", "I"]) == [(0, 2), (3, 6)]
    assert bio_to_spans(["O", "I", "I"]) == [(1, 3)]  # stray I starts a span
    assert bio_to_spans(["B-Species", "B-Species"]) == [(0, 1), (1, 2)]


def test_parse_conll():
    s = parse_conll(CONLL, "t")
    assert [x.id for x in s] == ["t-0", "t-1"]
    assert s[0].mention(s[0].spans[0]) == "Methanoregula formicica"
    assert s[1].spans == [(0, 1)]


def test_mentions_to_spans_whitespace_insensitive():
    toks = ["E", ".", "coli", "and", "E", ".", "coli", "K-12"]
    assert mentions_to_spans(toks, ["E. coli"]) == [(0, 3), (4, 7)]


def test_dictionary_longest_match():
    t = DictionaryTagger({"Escherichia", "Escherichia coli"})
    assert t.tag(["Escherichia", "coli", "x"]) == [(0, 2)]


def test_evaluate_seen_unseen():
    train = parse_conll("mouse\tB\n\n", "tr")
    gold = parse_conll("mouse\tB\nrat\tB\n\n", "g")  # one seen, one unseen
    pred = {gold[0].id: [(0, 1)]}  # finds only 'mouse'
    r = evaluate(gold, pred, train=train)
    assert r["all"]["recall"] == 0.5 and r["all"]["precision"] == 1.0
    assert r["seen"]["recall"] == 1.0 and r["unseen"]["recall"] == 0.0


def test_parse_mentions():
    assert parse_mentions('Sure: ```json\n["mice", "E. coli"]\n```') == ["mice", "E. coli"]
    assert parse_mentions("no species") is None


def test_expansions():
    from species_ner.dictionary.expand import abbreviate, pluralize
    # only two-word binomials are abbreviated
    assert abbreviate({"Caenorhabditis elegans", "Homo sapiens neanderthalensis", "bacterium"}) == {"C. elegans"}
    assert pluralize({"house mouse", "calf", "bee", "fox", "fly"}) == {"house mice", "calves", "bees", "foxes", "flies"}


def test_stoplist_and_prune():
    from species_ner.dictionary.prune import learn_stoplist
    base = DictionaryTagger({"gag", "mouse"})
    train = parse_conll("gag\tO\ngag\tO\nmouse\tB\n\n", "t")
    stop = learn_stoplist(base, train, min_fires=2, max_precision=0.5)
    assert stop == {"gag"}
    assert DictionaryTagger({"gag", "mouse"}, stoplist=stop).tag(["gag", "mouse"]) == [(1, 2)]


def test_undefined_metrics_are_none():
    from species_ner.evaluation import fmt
    train = parse_conll("mouse\tB\n\n", "tr")
    gold = parse_conll("rat\tB\n\n", "g")           # only an unseen mention
    r = evaluate(gold, {gold[0].id: []}, train=train)
    assert r["unseen"]["precision"] is None          # no predictions -> undefined, not 0
    assert r["unseen"]["recall"] == 0.0 and r["unseen"]["f1"] == 0.0
    assert r["seen"]["recall"] is None and r["seen"]["f1"] is None  # no seen gold at all
    assert fmt(None) == "n/a" and fmt(0.5) == "0.500"


def test_extend_spans():
    from species_ner.dictionary.postprocess import extend_span
    t = "Jiangella muralis sp . nov . was".split()
    assert extend_span(t, (0, 2)) == (0, 6)
    assert extend_span("HIV - 1 infects".split(), (0, 1)) == (0, 3)
    assert extend_span("Jiangella alba YIM 61503 ( T ) grows".split(), (0, 2)) == (0, 7)
    assert extend_span("Escherichia coli was grown".split(), (0, 2)) == (0, 2)   # no code -> unchanged
    assert extend_span("Bacillus subtilis A was".split(), (0, 2)) == (0, 2)       # code without digit -> unchanged


class _Scripted:
    """Fake LLM: answers with a fixed JSON list and fixed token usage (no network)."""
    name = "scripted"

    def __init__(self, answer='["mouse"]', fail_every=0):
        self.answer, self.calls, self.fail_every = answer, 0, fail_every

    def complete(self, prompt):
        from species_ner.llm.client import Completion
        self.calls += 1
        text = "not json" if self.fail_every and self.calls % self.fail_every == 0 else self.answer
        return Completion(text, input_tokens=1000, output_tokens=10, cached_tokens=0)


def test_llm_run_cost_cache_and_cap(tmp_path):
    from species_ner.llm.registry import ModelSpec
    from species_ner.llm.run import BudgetExceeded, run
    sents = parse_conll("a\tO\nmouse\tB\n\nmouse\tB\n\nrat\tO\n\n", "x")
    spec = ModelSpec("t", lambda: None, price_in=1.0, price_cached=0.1, price_out=2.0)   # $/M tokens
    llm = _Scripted()
    preds, st = run(llm, sents, lambda s: s.text, tmp_path, spec=spec)
    assert preds[sents[0].id] == [(1, 2)] and preds[sents[2].id] == []
    assert st.api_calls == 3 and st.input_tokens == 3000
    assert abs(st.new_cost_usd - 3 * (1000 * 1.0 + 10 * 2.0) / 1e6) < 1e-12
    # rerun is served from cache: no new calls, no new spend, same usage reported
    preds2, st2 = run(llm, sents, lambda s: s.text, tmp_path, spec=spec)
    assert llm.calls == 3 and st2.api_calls == 0 and st2.new_cost_usd == 0 and preds2 == preds
    # hard spending cap stops a fresh run (separate cache dir)
    import pytest
    with pytest.raises(BudgetExceeded):
        run(_Scripted(), sents, lambda s: s.text, tmp_path / "other", spec=spec, max_new_cost=0.0015)


def test_llm_run_counts_format_failures(tmp_path):
    from species_ner.llm.run import run
    sents = parse_conll("mouse\tB\n\nmouse\tB\n\nmouse\tB\n\nmouse\tB\n\n", "y")
    _, st = run(_Scripted(fail_every=2), sents, lambda s: s.id + s.text, tmp_path)  # distinct prompts -> no cache hits
    assert st.format_failures == 2 and st.n == 4


def test_claude_cli_backend_parses_usage(monkeypatch):
    import json
    import subprocess
    from species_ner.llm.client import ClaudeCLILLM
    seen = {}

    def fake_run(cmd, input, **kw):
        seen.update(cmd=cmd, input=input, env=kw["env"], cwd=kw["cwd"])
        out = {"is_error": False, "result": '["mice"]', "stop_reason": "end_turn",
               "usage": {"input_tokens": 2, "cache_read_input_tokens": 540, "cache_creation_input_tokens": 0, "output_tokens": 9}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    c = ClaudeCLILLM("claude-haiku-5-5", effort="low").complete("hello")
    assert (c.text, c.input_tokens, c.cached_tokens, c.output_tokens) == ('["mice"]', 542, 540, 9)
    assert seen["input"] == "hello" and seen["env"]["MAX_THINKING_TOKENS"] == "0"
    assert "--tools" in seen["cmd"] and "--effort" in seen["cmd"] and seen["cwd"] != "/home/dario/textmining/project"


def test_claude_cli_backend_raises_on_error(monkeypatch):
    import json
    import subprocess
    import pytest
    from species_ner.llm.client import ClaudeCLILLM
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, json.dumps({"is_error": True, "result": "usage limit reached"}), ""))
    with pytest.raises(RuntimeError, match="usage limit"):
        ClaudeCLILLM("claude-haiku-5-5").complete("x")


def test_prompt_variants():
    from species_ner.llm import prompts
    from species_ner.data import Sentence
    s = Sentence("x", ["mice", "grew"], [(0, 1)])
    p0 = prompts.instruction("P0")
    assert p0 == ("Extract all species names (scientific names and common names of organisms) from the biomedical text. "
                  "Return a JSON list of the exact strings as they appear in the text, or [] if there are none. Return only the JSON.")
    p1 = prompts.instruction("P1")
    assert "Do NOT mark" in p1 and p1.startswith(prompts.HEAD) and p1.endswith(prompts.TAIL) and '"patients"' not in p1
    assert '"patients"' in prompts.instruction("P2", "linnaeus").split("Do NOT mark")[0]      # tagged in LINNAEUS
    assert '"patients"' in prompts.instruction("P2", "s800").split("Do NOT mark")[1]          # excluded in S800
    assert prompts.zero_shot(s) == f"{p0}\n\nText: mice grew\nAnswer:"
    import pytest
    with pytest.raises(ValueError):
        prompts.instruction("P2")


def test_canonical_span_and_modes():
    from species_ner.evaluation import canonical_span, evaluate, error_breakdown
    from species_ner.data import Sentence
    toks = "Variovorax paradoxus strain B4 grows".split()
    assert canonical_span(toks, (0, 4)) == (0, 2)                                   # strain tail cut
    assert canonical_span("strain Bacillus subtilis".split(), (0, 3)) == (0, 3)     # leading 'strain' kept
    assert canonical_span("Jiangella muralis sp . nov . was".split(), (0, 5)) == (0, 2)
    assert canonical_span("Sorghum spp . grow".split(), (0, 3)) == (0, 3)           # 'spp .' is not 'sp . nov .'
    gold = [Sentence("a", toks, [(0, 2)])]
    pred = {"a": [(0, 4)]}                                                          # boundary variant
    assert evaluate(gold, pred)["all"]["f1"] == 0.0
    assert evaluate(gold, pred, mode="overlap")["all"]["f1"] == 1.0
    assert evaluate(gold, pred, mode="canonical")["all"]["f1"] == 1.0
    assert error_breakdown(gold, pred) == {"tp": 0, "boundary_only": 1, "pure_fp": 0, "pure_fn": 0}
    assert error_breakdown(gold, {"a": []})["pure_fn"] == 1 and error_breakdown(gold, {"a": [(4, 5)]})["pure_fp"] == 1


def test_seen_by_overlap():
    from species_ner.evaluation import evaluate
    train = parse_conll("Variovorax\tB\nparadoxus\tI\n\n", "tr")                    # seen mention: "variovorax paradoxus"
    gold = parse_conll("Variovorax\tB\nparadoxus\tI\nstrain\tO\nB4\tO\n\n", "g")
    pred = {gold[0].id: [(0, 4)]}
    by_surface = evaluate(gold, pred, train=train)
    by_overlap = evaluate(gold, pred, train=train, seen_by="overlap")
    assert by_surface["unseen"]["n_pred"] == 1 and by_surface["seen"]["n_pred"] == 0   # boundary variant looks 'unseen'
    assert by_overlap["seen"]["n_pred"] == 1 and by_overlap["unseen"]["n_pred"] == 0   # inherits the seen label


def test_bootstrap():
    from species_ner.stats import bootstrap_ci, paired_bootstrap
    gold = parse_conll("".join(f"mouse\tB\n\nrat\tO\n\n" for _ in range(40)), "b")
    good = {s.id: list(s.spans) for s in gold}
    bad = {s.id: [] for s in gold}
    ci = bootstrap_ci(gold, good, n=200)
    assert ci["f1"]["point"] == 1.0 and ci["f1"]["lo"] == 1.0
    d = paired_bootstrap(gold, good, bad, n=200)
    assert d["diff"] == 1.0 and d["p_not_better"] == 0.0
    assert bootstrap_ci(gold, good, n=50, seed=3) == bootstrap_ci(gold, good, n=50, seed=3)     # deterministic


def test_prompt_p1b_differs_from_p1_only_by_the_strain_rule():
    from species_ner.llm import prompts
    p1, p1b = prompts.instruction("P1"), prompts.instruction("P1b")
    assert "including a strain, isolate or serotype" in p1 and "including a strain, isolate or serotype" not in p1b
    assert "Variovorax paradoxus strain B4" in p1b and "Variovorax" not in p1
    assert p1b.startswith(prompts.HEAD) and p1b.endswith(prompts.TAIL)
    assert prompts.instruction("P2", "s800") != p1b


def test_llm_run_parallel_matches_sequential_and_cap_stops(tmp_path):
    import pytest
    from species_ner.llm.registry import ModelSpec
    from species_ner.llm.run import BudgetExceeded, run
    text = "".join(f"tok{i}\tO\n" + ("mouse\tB\n" if i % 3 == 0 else "") + "\n" for i in range(60))
    sents = parse_conll(text, "p")
    spec = ModelSpec("t", lambda: None, price_in=1.0, price_cached=0.1, price_out=2.0)
    seq, st1 = run(_Scripted(), sents, lambda s: s.id + s.text, tmp_path / "a", spec=spec)
    par, st2 = run(_Scripted(), sents, lambda s: s.id + s.text, tmp_path / "b", spec=spec, workers=6)
    assert par == seq and st2.n == st1.n == 60 and st2.api_calls == 60
    assert abs(st2.new_cost_usd - st1.new_cost_usd) < 1e-12
    llm = _Scripted()
    with pytest.raises(BudgetExceeded):
        run(llm, sents, lambda s: s.id + s.text, tmp_path / "c", spec=spec, max_new_cost=0.003, workers=4)   # 3 calls ~ $0.001 each
    assert llm.calls < 60                                                                                      # new calls were stopped
