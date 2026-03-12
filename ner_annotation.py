"""
ner_annotation.py
-----------------
Annotates medical sentences with custom NER labels:
  - DISEASE   : medical conditions and diseases
  - DRUG      : medication and drug names
  - SYMPTOM   : symptoms reported by patients
  - DOSAGE    : dosage information (e.g., 500mg, 10 units)

Uses spaCy PhraseMatcher + regex for rule-based annotation,
then exports annotations in spaCy training format and CoNLL/IOB format.
"""

import json
import re
import spacy
from spacy.matcher import PhraseMatcher
from pathlib import Path

# ── Label dictionaries ────────────────────────────────────────────────────────

DISEASES = [
    "diabetes", "hypertension", "asthma", "pneumonia", "rheumatoid arthritis",
    "type 2 diabetes", "migraine", "acid reflux", "stomach ulcer",
    "acute kidney injury", "deep vein thrombosis", "breast cancer", "depression",
    "anxiety", "hypothyroidism", "appendicitis", "osteoporosis", "psoriasis",
    "chronic obstructive pulmonary disease", "lymphoma", "ankylosing spondylitis",
    "schizophrenia", "glaucoma", "eczema", "atrial fibrillation", "epilepsy",
    "dementia", "alzheimer's disease", "panic disorder", "polycystic ovary syndrome",
    "heart failure", "tuberculosis", "parkinson's disease", "bacterial infection",
    "respiratory tract infection", "urinary tract infection", "food poisoning",
    "high cholesterol", "vitamin k deficiency"
]

DRUGS = [
    "metformin", "ibuprofen", "amlodipine", "salbutamol", "amoxicillin",
    "insulin", "atorvastatin", "paracetamol", "sumatriptan", "omeprazole",
    "lisinopril", "warfarin", "penicillin", "tamoxifen", "sertraline",
    "levothyroxine", "cetirizine", "methotrexate", "loratadine", "tiotropium",
    "azithromycin", "risperidone", "timolol", "ciprofloxacin", "prednisolone",
    "digoxin", "ondansetron", "phenytoin", "donepezil", "simvastatin",
    "clonazepam", "furosemide", "rifampicin", "levodopa", "calcium supplements",
    "iv fluids"
]

SYMPTOMS = [
    "headache", "nausea", "fever", "cough", "chest pain", "shortness of breath",
    "fatigue", "joint pain", "dizziness", "blurred vision", "rash", "itching",
    "vomiting", "abdominal pain", "runny nose", "drowsiness", "dry mouth",
    "back pain", "stiffness", "weight gain", "hair loss", "skin redness",
    "peeling", "confusion", "memory loss", "muscle cramps", "weakness",
    "tremors", "rigidity", "bleeding gums", "bruising", "swollen lymph nodes",
    "inflammation", "allergic reactions", "side effects", "mild fever"
]


def build_matcher(nlp):
    """Build a PhraseMatcher for diseases, drugs, and symptoms."""
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("DISEASE", [nlp.make_doc(d) for d in DISEASES])
    matcher.add("DRUG",    [nlp.make_doc(d) for d in DRUGS])
    matcher.add("SYMPTOM", [nlp.make_doc(d) for d in SYMPTOMS])
    return matcher


def extract_dosages(text):
    """
    Use regex to extract dosage spans like '500mg', '10 units', '50mcg'.
    Returns list of (start_char, end_char, 'DOSAGE').
    """
    pattern = r'\b\d+(\.\d+)?\s*(mg|mcg|ml|units?|g|iu)\b'
    dosages = []
    for m in re.finditer(pattern, text, re.IGNORECASE):
        dosages.append((m.start(), m.end(), "DOSAGE"))
    return dosages


def annotate(nlp, matcher, sentences):
    """
    Annotate each sentence and return list of annotation dicts.
    """
    annotated = []
    for item in sentences:
        text = item["text"]
        doc  = nlp(text)

        entities = []
        seen     = set()

        # PhraseMatcher entities
        for match_id, start, end in matcher(doc):
            label     = nlp.vocab.strings[match_id]
            span_text = doc[start:end].text
            char_start = doc[start].idx
            char_end   = doc[end - 1].idx + len(doc[end - 1].text)
            key = (char_start, char_end)
            if key not in seen:
                seen.add(key)
                entities.append({
                    "start": char_start,
                    "end":   char_end,
                    "label": label,
                    "text":  span_text
                })

        # Regex dosage entities
        for start, end, label in extract_dosages(text):
            key = (start, end)
            if key not in seen:
                seen.add(key)
                entities.append({
                    "start": start,
                    "end":   end,
                    "label": label,
                    "text":  text[start:end]
                })

        entities.sort(key=lambda x: x["start"])
        annotated.append({"id": item["id"], "text": text, "entities": entities})

    return annotated


def to_spacy_format(annotated):
    """Convert to spaCy training format: (text, {"entities": [(start, end, label)]})"""
    training_data = []
    for item in annotated:
        ents = [(e["start"], e["end"], e["label"]) for e in item["entities"]]
        training_data.append((item["text"], {"entities": ents}))
    return training_data


def to_conll_iob(nlp, annotated):
    """
    Convert annotations to CoNLL IOB format.
    Returns list of lines (token \\t label).
    """
    lines = []
    for item in annotated:
        doc  = nlp(item["text"])
        ents = item["entities"]

        # Build char-level label map
        char_label = {}
        for e in ents:
            for i in range(e["start"], e["end"]):
                if i == e["start"]:
                    char_label[i] = f"B-{e['label']}"
                else:
                    char_label[i] = f"I-{e['label']}"

        for token in doc:
            label = char_label.get(token.idx, "O")
            lines.append(f"{token.text}\t{label}")
        lines.append("")   # blank line between sentences

    return lines


def print_summary(annotated):
    """Print a quick summary of annotation counts."""
    counts = {"DISEASE": 0, "DRUG": 0, "SYMPTOM": 0, "DOSAGE": 0}
    for item in annotated:
        for e in item["entities"]:
            counts[e["label"]] = counts.get(e["label"], 0) + 1

    print("\n── Annotation Summary ──────────────────")
    print(f"  Total sentences : {len(annotated)}")
    for label, count in counts.items():
        print(f"  {label:<10} : {count} entities")
    print("────────────────────────────────────────\n")


def main():
    print("Loading spaCy model...")
    nlp     = spacy.load("en_core_web_sm")
    matcher = build_matcher(nlp)

    print("Loading sentences...")
    with open("data/medical_sentences.json") as f:
        sentences = json.load(f)

    print("Annotating...")
    annotated = annotate(nlp, matcher, sentences)
    print_summary(annotated)

    # Save annotated JSON
    out_json = Path("data/annotated.json")
    with open(out_json, "w") as f:
        json.dump(annotated, f, indent=2)
    print(f"Saved annotated JSON → {out_json}")

    # Save spaCy training format
    spacy_data = to_spacy_format(annotated)
    out_spacy  = Path("data/spacy_train.json")
    with open(out_spacy, "w") as f:
        json.dump(spacy_data, f, indent=2)
    print(f"Saved spaCy training data → {out_spacy}")

    # Save CoNLL IOB format
    iob_lines = to_conll_iob(nlp, annotated)
    out_iob   = Path("data/annotations.conll")
    with open(out_iob, "w") as f:
        f.write("\n".join(iob_lines))
    print(f"Saved CoNLL IOB format → {out_iob}")

    # Preview first 3 annotations
    print("\n── Sample Annotations (first 3) ────────")
    for item in annotated[:3]:
        print(f"\n[{item['id']}] {item['text']}")
        for e in item["entities"]:
            print(f"     {e['label']:<10} → \"{e['text']}\"")
    print("────────────────────────────────────────")


if __name__ == "__main__":
    main()