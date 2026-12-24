"""Convention diagnostic for ANY predictions file on LINNAEUS test: recall on person-word mentions (patients, people, children, ...) vs all other mentions.
Usage: uv run python scripts/person_word_diagnostic.py results/predictions/<file>.jsonl      (the S800-trained models are expected to score ~0 on the first group)"""
import sys
from pathlib import Path
from species_ner import data, predictions
PERSON = {"patient", "patients", "people", "persons", "person", "children", "women", "woman", "men", "man", "participants", "participant", "boys", "girls", "infants"}
pred = predictions.read(Path(sys.argv[1])); r = {"person words": [0, 0], "all other mentions": [0, 0]}; fp_person = 0
for s in data.load("linnaeus", "test"):
    p = set(pred.get(s.id, []))
    for sp in s.spans:
        k = "person words" if s.mention(sp).lower() in PERSON else "all other mentions"; r[k][1] += 1; r[k][0] += sp in p
for k, (a, b) in r.items(): print(f"recall on {k:20s}: {a}/{b} = {100*a/b:.1f}%")
