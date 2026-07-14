"""
Graph RAG (Neo4j) - CLI entrypoint.

Usage:
    python -m src.main ingest              Load sample data into Neo4j
    python -m src.main ask "question"      Ask a single question
    python -m src.main interactive         Interactive Q&A loop
    python -m src.main test                Run all sample test questions,
                                            print + save results to
                                            data/sample_outputs/results.json
    python -m src.main extract             Demo: extract triples from
                                            data/sample_inputs/team_notes.txt

All commands accept --offline to use the in-memory MockGraphService instead
of a live Neo4j connection (useful without Docker/AuraDB set up).
"""
import argparse
import json
import sys

from src.config import Config
from src.services.graph_db import Neo4jService
from src.services.mock_graph_db import MockGraphService
from src.services.query_engine import GraphRAGEngine
from src.services.extractor import extract_triples_from_text
from src.utils.data_loader import load_knowledge_data, load_test_questions, save_json


def get_graph_service(offline: bool):
    entities, relationships = load_knowledge_data(Config.SAMPLE_DATA_PATH)
    if offline:
        return MockGraphService(entities, relationships)
    service = Neo4jService()
    service.verify_connectivity()
    return service


def cmd_ingest(args):
    entities, relationships = load_knowledge_data(Config.SAMPLE_DATA_PATH)
    if args.offline:
        print("Offline mode: nothing to ingest, MockGraphService loads data in memory.")
        return
    service = Neo4jService()
    service.verify_connectivity()
    service.clear_database()
    service.ingest(entities, relationships)
    print(f"Ingested {len(entities)} entities and {len(relationships)} relationships into Neo4j.")
    service.close()


def cmd_ask(args):
    graph = get_graph_service(args.offline)
    engine = GraphRAGEngine(graph)
    result = engine.answer(args.question)
    print(json.dumps(result, indent=2))
    if hasattr(graph, "close"):
        graph.close()


def cmd_interactive(args):
    graph = get_graph_service(args.offline)
    engine = GraphRAGEngine(graph)
    print("Graph RAG interactive mode. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = engine.answer(question)
        print(json.dumps(result, indent=2))
    if hasattr(graph, "close"):
        graph.close()


def cmd_test(args):
    graph = get_graph_service(args.offline)
    engine = GraphRAGEngine(graph)
    questions = load_test_questions("data/sample_inputs/test_questions.json")

    results = []
    for q in questions:
        result = engine.answer(q["question"])
        results.append({"id": q["id"], "question": q["question"], **result})
        print(f"[{q['id']}] {q['question']}")
        print(json.dumps(result, indent=2))
        print("-" * 60)

    save_json(results, "data/sample_outputs/results.json")
    print(f"\nSaved {len(results)} results to data/sample_outputs/results.json")
    if hasattr(graph, "close"):
        graph.close()


def cmd_extract(args):
    entities, _ = load_knowledge_data(Config.SAMPLE_DATA_PATH)
    name_to_id = {e["name"]: e["id"] for e in entities}
    with open("data/sample_inputs/team_notes.txt", "r", encoding="utf-8") as f:
        text = f.read()
    triples = extract_triples_from_text(text, name_to_id)
    for t in triples:
        print(f"{t['source']} -[{t['type']}]-> {t['target']}   (from: \"{t['sentence']}\")")
    print(f"\nExtracted {len(triples)} relationship triples from team_notes.txt")


def main():
    parser = argparse.ArgumentParser(description="Graph RAG with Neo4j")
    parser.add_argument("--offline", action="store_true", help="Use in-memory mock graph instead of Neo4j")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest")
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    sub.add_parser("interactive")
    sub.add_parser("test")
    sub.add_parser("extract")

    args = parser.parse_args()
    commands = {
        "ingest": cmd_ingest,
        "ask": cmd_ask,
        "interactive": cmd_interactive,
        "test": cmd_test,
        "extract": cmd_extract,
    }
    commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
