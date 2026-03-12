"""
train_ner.py
------------
Trains a spaCy NER model on the annotated medical dataset.
Saves the trained model to models/medical_ner/

Usage:
    python train_ner.py
"""

import json
import random
import warnings
from pathlib import Path

import spacy
from spacy.training import Example
from spacy.util import minibatch, compounding

warnings.filterwarnings("ignore")


LABELS    = ["DISEASE", "DRUG", "SYMPTOM", "DOSAGE"]
N_ITER    = 30
MODEL_DIR = Path("models/medical_ner")


def load_training_data(path="data/spacy_train.json"):
    with open(path) as f:
        raw = json.load(f)

    # Filter out overlapping entities (spaCy requirement)
    clean = []
    for text, annot in raw:
        ents = annot["entities"]
        filtered, seen = [], set()
        for start, end, label in sorted(ents, key=lambda x: x[0]):
            overlap = any(s < end and start < e for s, e in seen)
            if not overlap:
                filtered.append((start, end, label))
                seen.add((start, end))
        clean.append((text, {"entities": filtered}))
    return clean


def train(training_data):
    print("Initialising blank spaCy model...")
    nlp = spacy.blank("en")

    # Add NER pipe
    ner = nlp.add_pipe("ner", last=True)
    for label in LABELS:
        ner.add_label(label)

    # Convert to Example objects
    examples = []
    for text, annots in training_data:
        doc = nlp.make_doc(text)
        examples.append(Example.from_dict(doc, annots))

    # Training loop
    optimizer = nlp.begin_training()
    print(f"Training for {N_ITER} iterations on {len(examples)} examples...\n")

    best_loss = float("inf")
    for i in range(N_ITER):
        random.shuffle(examples)
        losses = {}
        batches = minibatch(examples, size=compounding(4.0, 32.0, 1.001))
        for batch in batches:
            nlp.update(batch, drop=0.3, losses=losses)

        loss = losses.get("ner", 0)
        marker = " ◀ best" if loss < best_loss else ""
        if loss < best_loss:
            best_loss = loss
        print(f"  Iter {i+1:>3}/{N_ITER}  |  Loss: {loss:.4f}{marker}")

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(MODEL_DIR)
    print(f"\nModel saved → {MODEL_DIR}")
    return nlp


def evaluate(nlp, training_data):
    """Quick evaluation on training data to verify model learned."""
    print("\n── Sample Predictions ──────────────────")
    for text, _ in training_data[:5]:
        doc = nlp(text)
        print(f"\nText: {text}")
        if doc.ents:
            for ent in doc.ents:
                print(f"  {ent.label_:<10} → \"{ent.text}\"")
        else:
            print("  (no entities found)")
    print("────────────────────────────────────────")


def main():
    print("Loading training data...")
    training_data = load_training_data()
    print(f"Loaded {len(training_data)} annotated sentences.")

    nlp = train(training_data)
    evaluate(nlp, training_data)

    print("\nDone! Load your model with:")
    print(f"  nlp = spacy.load('{MODEL_DIR}')")


if __name__ == "__main__":
    main()