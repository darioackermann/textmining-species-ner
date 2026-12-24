"""Is the third-party gateway's "claude-sonnet-5-5" the same model as the official one?

Same 100 S800 validation sentences / prompt as the earlier official-login (`claude -p`) pilots. Compares predicted span
sets pairwise:  ceiling = official Sonnet vs a SECOND official pass (sampling noise, no temperature control);
floor  = official Sonnet vs official Haiku 5.5 (a genuinely different model);  test = official Sonnet vs gateway Sonnet.
If gateway~ceiling and clearly above floor, the gateway is plausibly the real model. Evidence, not proof.
"""
import datetime, json, random
from pathlib import Path
from species_ner import data, predictions
from species_ner.env import load_dotenv
from species_ner.evaluation import evaluate
from species_ner.llm import prompts, registry
from species_ner.llm.run import RunStats, run

load_dotenv()
R = Path("results")
sents = data.load("s800", "validation")
sub = random.Random(0).sample(sents, 100)
pool = data.load("linnaeus", "train")
tag0 = "source=linnaeus__target=s800-validation-n100-seed0"
preds = {
    "official-sonnet-1": predictions.read(R / "predictions" / f"llm-cli-claude-sonnet-5-5__shots=0__{tag0}.jsonl"),
    "official-haiku": predictions.read(R / "predictions" / f"llm-cli-claude-haiku-5-5__shots=0__{tag0}.jsonl"),
}
for key, cache in [("gw-claude-sonnet-5-5", "gw-sonnet"), ("gw-claude-haiku-5-5", "gw-haiku"), ("cli-claude-sonnet-5-5", "cli-sonnet-pass2")]:
    spec = registry.MODELS[key]; llm = spec.make(); st = RunStats()
    p, _ = run(llm, sub, prompts.zero_shot, R / "llm_cache" / f"identity-{cache}", spec=spec, max_new_cost=1.0, stats=st)
    name = {"gw-claude-sonnet-5-5": "gateway-sonnet", "gw-claude-haiku-5-5": "gateway-haiku", "cli-claude-sonnet-5-5": "official-sonnet-2"}[key]
    preds[name] = p
    res = evaluate(sub, p, train=pool)
    (R / "llm" / f"llm-{key}__identity-check__{tag0}.json").write_text(json.dumps(
        {"model_config": llm.name, "date": datetime.date.today().isoformat(), "status": "ok (identity check)", "stats": st.as_dict(), "metrics": res}, indent=1))
    a = res["all"]
    print(f"{name:18s} F1 vs gold={a['f1']:.3f}  tokens in={st.new_input_tokens} out={st.new_output_tokens} calls={st.api_calls}", flush=True)

def agree(a, b):
    ref = [type(s)(s.id, s.tokens, list(preds[b].get(s.id, []))) for s in sub]   # treat b as "gold"
    f1 = evaluate(ref, preds[a])["all"]["f1"]
    same = sum(set(preds[a].get(s.id, [])) == set(preds[b].get(s.id, [])) for s in sub)
    return f1, same
pairs = [("official-sonnet-1", "official-sonnet-2", "CEILING  official vs official (2nd pass)"),
         ("official-sonnet-1", "gateway-sonnet", "TEST     official vs gateway sonnet"),
         ("official-sonnet-2", "gateway-sonnet", "TEST     official(2nd) vs gateway sonnet"),
         ("official-sonnet-1", "official-haiku", "FLOOR    official sonnet vs official haiku-5-5"),
         ("gateway-haiku", "official-haiku", "TEST     gateway haiku vs official haiku"),
         ("gateway-sonnet", "gateway-haiku", "FLOOR    gateway sonnet vs gateway haiku")]
print("\npairwise agreement on predicted mentions (mention-level F1, identical-sentence count out of 100):")
for a, b, label in pairs:
    f1, same = agree(a, b)
    print(f"  {label:48s} F1={f1:.3f}  identical sentences={same}")
