"""
app.py
------
Streamlit UI for reviewing and correcting NER annotations.

Features:
  - Browse annotated sentences
  - Visual entity highlighting
  - Label correction
  - Export corrected annotations
  - Annotation statistics dashboard

Usage:
    streamlit run app.py
"""

import json
from pathlib import Path
from collections import Counter

import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────

LABEL_COLORS = {
    "DISEASE": "#FF6B6B",
    "DRUG":    "#4ECDC4",
    "SYMPTOM": "#FFD93D",
    "DOSAGE":  "#A8E6CF",
}

DATA_PATH      = Path("data/annotated.json")
CORRECTED_PATH = Path("data/corrected.json")

# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    with open(DATA_PATH) as f:
        return json.load(f)


def save_corrected(data):
    with open(CORRECTED_PATH, "w") as f:
        json.dump(data, f, indent=2)


def highlight_entities(text, entities):
    """Return HTML string with entity spans highlighted."""
    if not entities:
        return f"<p style='font-size:16px'>{text}</p>"

    html   = ""
    cursor = 0
    for e in sorted(entities, key=lambda x: x["start"]):
        # Text before entity
        html += text[cursor:e["start"]]
        color = LABEL_COLORS.get(e["label"], "#DDD")
        html += (
            f'<mark style="background:{color};padding:2px 6px;'
            f'border-radius:4px;font-weight:bold">'
            f'{e["text"]}'
            f'<sup style="font-size:10px;margin-left:3px">{e["label"]}</sup>'
            f'</mark>'
        )
        cursor = e["end"]
    html += text[cursor:]
    return f"<p style='font-size:16px;line-height:2'>{html}</p>"


# ── App ───────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Medical NER Annotation Reviewer",
        page_icon="🏥",
        layout="wide"
    )

    st.title("🏥 Medical NER Annotation Reviewer")
    st.markdown("Review, correct, and export NER annotations for medical text.")

    data = load_data()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["📋 Review Annotations", "📊 Statistics", "📤 Export"])

    # ── Legend
    st.sidebar.markdown("---")
    st.sidebar.subheader("Entity Labels")
    for label, color in LABEL_COLORS.items():
        st.sidebar.markdown(
            f'<span style="background:{color};padding:3px 10px;'
            f'border-radius:4px;font-weight:bold">{label}</span>',
            unsafe_allow_html=True
        )

    # ── Review Page ───────────────────────────────────────────────────────────
    if page == "📋 Review Annotations":
        st.subheader("Annotation Review")

        idx = st.slider("Select sentence", 1, len(data), 1) - 1
        item = data[idx]

        st.markdown(f"**Sentence {item['id']} of {len(data)}**")
        st.markdown(
            highlight_entities(item["text"], item["entities"]),
            unsafe_allow_html=True
        )

        st.markdown("---")
        st.markdown("**Detected Entities:**")

        if item["entities"]:
            cols = st.columns(4)
            for i, e in enumerate(item["entities"]):
                color = LABEL_COLORS.get(e["label"], "#DDD")
                cols[i % 4].markdown(
                    f'<div style="background:{color};padding:8px;border-radius:6px;'
                    f'margin:4px;text-align:center">'
                    f'<b>{e["text"]}</b><br>'
                    f'<small>{e["label"]}</small></div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("No entities detected in this sentence.")

        # Correction section
        st.markdown("---")
        with st.expander("✏️ Correct this annotation"):
            st.markdown("Edit the raw JSON for this sentence's entities:")
            edited = st.text_area(
                "Entities JSON",
                value=json.dumps(item["entities"], indent=2),
                height=200
            )
            if st.button("Save correction"):
                try:
                    data[idx]["entities"] = json.loads(edited)
                    save_corrected(data)
                    st.success("Correction saved to data/corrected.json")
                except json.JSONDecodeError:
                    st.error("Invalid JSON. Please check your input.")

    # ── Statistics Page ───────────────────────────────────────────────────────
    elif page == "📊 Statistics":
        st.subheader("Annotation Statistics")

        all_entities = [e for item in data for e in item["entities"]]
        label_counts = Counter(e["label"] for e in all_entities)
        top_entities = Counter(e["text"].lower() for e in all_entities).most_common(10)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Sentences", len(data))
        col2.metric("Total Entities", len(all_entities))
        col3.metric("Avg Entities/Sentence", f"{len(all_entities)/len(data):.1f}")
        col4.metric("Unique Entity Types", len(label_counts))

        st.markdown("---")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**Entities by Label**")
            for label, count in label_counts.items():
                color = LABEL_COLORS.get(label, "#DDD")
                pct   = count / len(all_entities) * 100
                st.markdown(
                    f'<div style="display:flex;align-items:center;margin:6px 0">'
                    f'<span style="background:{color};padding:3px 10px;border-radius:4px;'
                    f'width:100px;display:inline-block;text-align:center;font-weight:bold">'
                    f'{label}</span>'
                    f'<div style="background:{color};height:20px;width:{pct*3:.0f}px;'
                    f'margin-left:10px;border-radius:3px"></div>'
                    f'<span style="margin-left:10px">{count} ({pct:.1f}%)</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        with col_b:
            st.markdown("**Top 10 Most Frequent Entities**")
            for entity, count in top_entities:
                st.markdown(f"- **{entity}** — {count}x")

    # ── Export Page ───────────────────────────────────────────────────────────
    elif page == "📤 Export":
        st.subheader("Export Annotations")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Export as JSON**")
            st.download_button(
                label="⬇️ Download annotated.json",
                data=json.dumps(data, indent=2),
                file_name="medical_ner_annotated.json",
                mime="application/json"
            )

        with col2:
            st.markdown("**Export as CoNLL IOB**")
            # Build IOB on the fly for download
            iob_lines = []
            import spacy as _spacy
            _nlp = _spacy.load("en_core_web_sm")
            for item in data:
                doc = _nlp(item["text"])
                char_label = {}
                for e in item["entities"]:
                    for i in range(e["start"], e["end"]):
                        char_label[i] = f"B-{e['label']}" if i == e["start"] else f"I-{e['label']}"
                for token in doc:
                    iob_lines.append(f"{token.text}\t{char_label.get(token.idx, 'O')}")
                iob_lines.append("")
            st.download_button(
                label="⬇️ Download annotations.conll",
                data="\n".join(iob_lines),
                file_name="medical_ner_annotations.conll",
                mime="text/plain"
            )

        st.markdown("---")
        st.markdown("**Preview (first 5 sentences)**")
        for item in data[:5]:
            st.markdown(
                highlight_entities(item["text"], item["entities"]),
                unsafe_allow_html=True
            )
            st.markdown("---")


if __name__ == "__main__":
    main()