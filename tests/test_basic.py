"""
Basic test suite. Runs entirely offline against MockGraphService so CI does
not need a live Neo4j instance.
"""
import json
from pathlib import Path

import pytest

from src.services.mock_graph_db import MockGraphService
from src.services.query_engine import GraphRAGEngine
from src.services.extractor import extract_triples_from_text
from src.utils.data_loader import load_knowledge_data, load_test_questions

DATA_PATH = "data/sample_inputs/knowledge_data.json"


@pytest.fixture(scope="module")
def graph_data():
    entities, relationships = load_knowledge_data(DATA_PATH)
    return entities, relationships


@pytest.fixture(scope="module")
def graph(graph_data):
    entities, relationships = graph_data
    return MockGraphService(entities, relationships)


@pytest.fixture(scope="module")
def engine(graph):
    # No LLM key in CI -> engine falls back to template-based answers.
    return GraphRAGEngine(graph, llm_caller=lambda prompt: None)


# ---------- Data requirements ----------

def test_minimum_entity_count(graph_data):
    entities, _ = graph_data
    assert len(entities) >= 10


def test_minimum_relationship_count(graph_data):
    _, relationships = graph_data
    assert len(relationships) >= 15


def test_minimum_entity_types(graph_data):
    entities, _ = graph_data
    types = {e["type"] for e in entities}
    assert len(types) >= 3


def test_relationships_reference_valid_entities(graph_data):
    entities, relationships = graph_data
    ids = {e["id"] for e in entities}
    for r in relationships:
        assert r["source"] in ids
        assert r["target"] in ids


# ---------- Entity matching ----------

def test_match_entities_finds_known_person(engine):
    matched = engine.match_entities("Who does Ali work with?")
    names = {m["name"] for m in matched}
    assert "Ali" in names


def test_match_entities_multiple(engine):
    matched = engine.match_entities("Does Ali manage Sara or does Sara manage Ali?")
    names = {m["name"] for m in matched}
    assert {"Ali", "Sara"}.issubset(names)


# ---------- Retrieval ----------

def test_retrieve_context_returns_edges(engine):
    matched, triples = engine.retrieve_context("What does Ali work on?")
    assert matched
    assert len(triples) > 0
    assert all(len(t) == 3 for t in triples)


def test_format_graph_context_shape(engine):
    _, triples = engine.retrieve_context("What does Ali work on?")
    formatted = engine.format_graph_context(triples)
    assert all(" -> " in edge for edge in formatted)


# ---------- Answer generation (fallback, offline) ----------

def test_answer_has_required_keys(engine):
    result = engine.answer("Who works on the RAG Chatbot project?")
    assert set(["answer", "graph_context", "confidence"]).issubset(result.keys())


def test_answer_unknown_entity_low_confidence(engine):
    result = engine.answer("What does Zorblax do?")
    assert result["confidence"] == "low"


def test_answer_contains_expected_relationship(engine):
    result = engine.answer("Who manages Ali?")
    joined = " ".join(result["graph_context"]).lower()
    assert "manages" in joined


# ---------- Extraction from raw text ----------

def test_extraction_from_text(graph_data):
    entities, _ = graph_data
    name_to_id = {e["name"]: e["id"] for e in entities}
    text = Path("data/sample_inputs/team_notes.txt").read_text(encoding="utf-8")
    triples = extract_triples_from_text(text, name_to_id)
    assert len(triples) > 5
    rel_types = {t["type"] for t in triples}
    assert "WORKS_ON" in rel_types
    assert "USES" in rel_types


# ---------- Test question bank ----------

def test_at_least_ten_test_questions():
    questions = load_test_questions("data/sample_inputs/test_questions.json")
    assert len(questions) >= 10


def test_all_test_questions_get_an_answer(engine):
    questions = load_test_questions("data/sample_inputs/test_questions.json")
    for q in questions:
        result = engine.answer(q["question"])
        assert result["answer"]
        assert isinstance(result["graph_context"], list)
