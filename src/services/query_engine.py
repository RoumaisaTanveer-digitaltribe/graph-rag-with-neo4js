"""
GraphRAGEngine: the retrieval + generation pipeline.

1. Match entity mentions in the user's question against known graph entities.
2. Pull each matched entity's local neighborhood from Neo4j via Cypher
   (see Neo4jService.get_context_for_entity).
3. Format the retrieved triples as human-readable graph paths.
4. Ask an LLM (OpenRouter) to answer strictly from that graph context,
   with a template-based fallback if no API key is configured.
"""
import json
import re

import requests

from src.config import Config


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower())


class GraphRAGEngine:
    def __init__(self, graph_service, llm_caller=None):
        """
        graph_service: Neo4jService or MockGraphService (same interface).
        llm_caller: optional callable(prompt: str) -> str, injectable for testing.
        """
        self.graph = graph_service
        self._llm_caller = llm_caller or self._call_openrouter
        self._entity_cache = None

    # ---------- Entity matching ----------

    def _entities(self):
        if self._entity_cache is None:
            self._entity_cache = self.graph.get_all_entity_names()
        return self._entity_cache

    def match_entities(self, question: str):
        norm_q = _normalize(question)
        matched = []
        for e in self._entities():
            if _normalize(e["name"]) in norm_q:
                matched.append(e)
        # prefer longer/more specific names first, dedupe by id
        matched.sort(key=lambda e: len(e["name"]), reverse=True)
        seen, result = set(), []
        for e in matched:
            if e["id"] not in seen:
                seen.add(e["id"])
                result.append(e)
        return result

    # ---------- Retrieval ----------

    def retrieve_context(self, question: str):
        matched = self.match_entities(question)
        all_triples = []
        seen_edges = set()
        for e in matched:
            triples = self.graph.get_context_for_entity(
                e["id"],
                depth=Config.GRAPH_CONTEXT_DEPTH,
                limit=Config.MAX_CONTEXT_EDGES,
            )
            for t in triples:
                if t not in seen_edges:
                    seen_edges.add(t)
                    all_triples.append(t)
        return matched, all_triples

    @staticmethod
    def format_graph_context(triples):
        return [f"{s} -> {r} -> {o}" for s, r, o in triples]

    # ---------- Generation ----------

    def _call_openrouter(self, prompt: str) -> str:
        if not Config.OPENROUTER_API_KEY:
            return None
        try:
            resp = requests.post(
                Config.OPENROUTER_BASE_URL,
                headers={
                    "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": Config.OPENROUTER_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return None

    @staticmethod
    def _build_prompt(question: str, graph_context: list[str]) -> str:
        context_block = "\n".join(graph_context) if graph_context else "(no graph context found)"
        return (
            "You answer questions using ONLY the graph relationships given below. "
            "Do not use outside knowledge. If the context is insufficient, say so.\n\n"
            f"Graph context (source -> RELATIONSHIP -> target):\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Respond with ONLY a JSON object, no markdown fences, in this exact shape:\n"
            '{"answer": "<one or two sentence answer>", '
            '"graph_context": ["<edge1>", "<edge2>"], '
            '"confidence": "high|medium|low"}'
        )

    @staticmethod
    def _fallback_answer(question: str, graph_context: list[str]) -> dict:
        """Template-based answer used when no LLM key is configured, so the
        system still produces a valid, useful response offline."""
        if not graph_context:
            return {
                "answer": "I couldn't find any related entities or relationships for that question.",
                "graph_context": [],
                "confidence": "low",
            }
        summary = "; ".join(graph_context[:5])
        return {
            "answer": f"Based on the graph, the relevant relationships are: {summary}.",
            "graph_context": graph_context,
            "confidence": "medium",
        }

    def answer(self, question: str) -> dict:
        matched, triples = self.retrieve_context(question)
        graph_context = self.format_graph_context(triples)

        if not matched:
            return {
                "answer": "I couldn't identify any known entities in that question.",
                "graph_context": [],
                "confidence": "low",
            }

        prompt = self._build_prompt(question, graph_context)
        raw = self._llm_caller(prompt)

        if raw:
            cleaned = raw.strip().strip("`")
            cleaned = re.sub(r"^json", "", cleaned.strip(), flags=re.IGNORECASE).strip()
            try:
                parsed = json.loads(cleaned)
                parsed.setdefault("graph_context", graph_context)
                return parsed
            except json.JSONDecodeError:
                pass  # fall through to template fallback

        return self._fallback_answer(question, graph_context)
