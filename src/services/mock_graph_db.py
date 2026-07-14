"""
MockGraphService: in-memory stand-in for Neo4jService.

Exposes the same interface used by the query engine (get_all_entity_names,
get_context_for_entity) so the rest of the app / tests can run without a
live Neo4j connection. Useful for CI and for quick offline demos.
"""
from collections import defaultdict


class MockGraphService:
    def __init__(self, entities, relationships):
        self.entities = {e["id"]: e for e in entities}
        self.relationships = relationships
        self._adj = defaultdict(list)  # id -> list of (rel_type, other_id, direction)
        for r in relationships:
            self._adj[r["source"]].append((r["type"], r["target"], "out"))
            self._adj[r["target"]].append((r["type"], r["source"], "in"))

    def close(self):
        pass

    def get_all_entity_names(self):
        return [{"id": e["id"], "name": e["name"]} for e in self.entities.values()]

    def get_context_for_entity(self, entity_id: str, depth: int = 2, limit: int = 15):
        visited_edges = set()
        triples = []
        frontier = [entity_id]
        seen_nodes = {entity_id}

        for _ in range(depth):
            next_frontier = []
            for node_id in frontier:
                for rel_type, other_id, direction in self._adj.get(node_id, []):
                    edge_key = (
                        (node_id, rel_type, other_id)
                        if direction == "out"
                        else (other_id, rel_type, node_id)
                    )
                    if edge_key in visited_edges:
                        continue
                    visited_edges.add(edge_key)

                    src_name = self.entities[edge_key[0]]["name"]
                    tgt_name = self.entities[edge_key[2]]["name"]
                    triples.append((src_name, edge_key[1], tgt_name))

                    if other_id not in seen_nodes:
                        seen_nodes.add(other_id)
                        next_frontier.append(other_id)

                    if len(triples) >= limit:
                        return triples
            frontier = next_frontier
        return triples
