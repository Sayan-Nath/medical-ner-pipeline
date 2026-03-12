# Medical NER Annotation Pipeline

A custom Named Entity Recognition (NER) pipeline for medical text, built with spaCy. Annotates sentences with four entity types and provides a Streamlit-based review UI.

## Entity Labels

| Label | Description | Example |
|-------|-------------|---------|
| `DISEASE` | Medical conditions and diseases | *diabetes, hypertension* |
| `DRUG` | Medication and drug names | *Metformin, Ibuprofen* |
| `SYMPTOM` | Symptoms reported by patients | *headache, fatigue* |
| `DOSAGE` | Dosage information | *500mg, 10 units* |

## Project Structure

```
ner_pipeline/
├── data/
│   ├── medical_sentences.json   # 50 raw medical sentences
│   ├── annotated.json           # Auto-annotated output
│   ├── spacy_train.json         # spaCy training format
│   └── annotations.conll        # CoNLL IOB format
├── models/
│   └── medical_ner/             # Trained spaCy model
├── ner_annotation.py            # Annotation pipeline
├── train_ner.py                 # Model training
├── app.py                       # Streamlit review UI
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

