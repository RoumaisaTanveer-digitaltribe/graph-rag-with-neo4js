"""
Lightweight, rule-based entity/relationship extractor.

For a take-home-scale Graph RAG demo, a full NER/relation-extraction model is
overkill. Instead we match known entity names against sentences and detect a
small set of relationship trigger phrases. This is enough to turn short text
documents (data/sample_inputs/team_notes.txt) into graph triples, in addition
to the manually curated knowledge_data.json.
"""
import re

# phrase -> relationship type. Longer/more specific phrases first.
TRIGGER_PHRASES = [
    ("is responsible for", "RESPONSIBLE_FOR"),
    ("is part of", "PART_OF"),
    ("belongs to", "BELONGS_TO"),
    ("collaborates with", "COLLABORATES_WITH"),
    ("manages", "MANAGES"),
    ("works on", "WORKS_ON"),
    ("uses", "USES"),
]


def _find_entity_span(text: str, names: list[str]):
    """Return (name, start, end) for the longest matching known entity name."""
    matches = []
    for name in names:
        for m in re.finditer(re.escape(name), text, flags=re.IGNORECASE):
            matches.append((name, m.start(), m.end()))
    return matches


def extract_triples_from_text(text: str, known_entities: dict):
    """
    known_entities: {name: id} lookup built from the entity catalog, so
    extracted triples can be tied back to canonical entity ids.

    Returns a list of dicts: {"source": id, "type": REL, "target": id, "sentence": str}
    """
    names = sorted(known_entities.keys(), key=len, reverse=True)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    triples = []
    for sentence in sentences:
        for phrase, rel_type in TRIGGER_PHRASES:
            idx = sentence.lower().find(phrase)
            if idx == -1:
                continue
            before = sentence[:idx]
            after = sentence[idx + len(phrase):]

            before_matches = _find_entity_span(before, names)
            after_matches = _find_entity_span(after, names)
            if not before_matches or not after_matches:
                continue

            # take the entity closest to the trigger phrase on each side
            subj = max(before_matches, key=lambda t: t[2])[0]
            obj = min(after_matches, key=lambda t: t[1])[0]

            if subj == obj:
                continue

            triples.append(
                {
                    "source": known_entities[subj],
                    "type": rel_type,
                    "target": known_entities[obj],
                    "sentence": sentence.strip(),
                }
            )
    return triples
