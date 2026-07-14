"""
Neo4jService: thin wrapper around the official neo4j Python driver.

Handles:
 - connecting to a local Neo4j instance or AuraDB
 - loading entities/relationships (ingestion)
 - Cypher-based context retrieval for a set of matched entity names
"""
from typing import Iterable
from neo4j import GraphDatabase

from src.config import Config


class Neo4jService:
    def __init__(self, uri=None, user=None, password=None, database=None):
        self.uri = uri or Config.NEO4J_URI
        self.user = user or Config.NEO4J_USER
        self.password = password or Config.NEO4J_PASSWORD
        self.database = database or Config.NEO4J_DATABASE
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        self._driver.close()

    def verify_connectivity(self):
        self._driver.verify_connectivity()

    # ---------- Ingestion ----------

    def clear_database(self):
        with self._driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def create_constraints(self):
        with self._driver.session(database=self.database) as session:
            session.run(
                "CREATE CONSTRAINT entity_id IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            )

    def load_entities(self, entities: Iterable[dict]):
        """Each node gets a generic :Entity label plus a label for its type,
        e.g. (:Entity:Person {id, name, ...props})."""
        with self._driver.session(database=self.database) as session:
            for e in entities:
                label = e["type"]
                query = (
                    f"MERGE (n:Entity:`{label}` {{id: $id}}) "
                    "SET n.name = $name, n.type = $type, n += $props"
                )
                session.run(
                    query,
                    id=e["id"],
                    name=e["name"],
                    type=e["type"],
                    props=e.get("props", {}),
                )

    def load_relationships(self, relationships: Iterable[dict]):
        with self._driver.session(database=self.database) as session:
            for r in relationships:
                rel_type = r["type"]
                query = (
                    "MATCH (a:Entity {id: $source}), (b:Entity {id: $target}) "
                    f"MERGE (a)-[:`{rel_type}`]->(b)"
                )
                session.run(query, source=r["source"], target=r["target"])

    def ingest(self, entities, relationships):
        self.create_constraints()
        self.load_entities(entities)
        self.load_relationships(relationships)

    # ---------- Retrieval ----------

    def get_all_entity_names(self):
        """Used by the query engine to fuzzy-match entity mentions in a question."""
        with self._driver.session(database=self.database) as session:
            result = session.run("MATCH (n:Entity) RETURN n.id AS id, n.name AS name")
            return [{"id": r["id"], "name": r["name"]} for r in result]

    def get_context_for_entity(self, entity_id: str, depth: int = 2, limit: int = 15):
        """
        Retrieves the local neighborhood of an entity up to `depth` hops,
        in both directions, and returns it as a list of readable path strings
        plus raw triples for downstream use.
        """
        query = f"""
        MATCH path = (n:Entity {{id: $entity_id}})-[r*1..{depth}]-(m:Entity)
        WITH path LIMIT $limit
        RETURN path
        """
        triples = []
        with self._driver.session(database=self.database) as session:
            result = session.run(query, entity_id=entity_id, limit=limit)
            for record in result:
                path = record["path"]
                for rel in path.relationships:
                    start = rel.start_node
                    end = rel.end_node
                    triples.append(
                        (
                            start.get("name", start.get("id")),
                            rel.type,
                            end.get("name", end.get("id")),
                        )
                    )
        return triples

    def run_cypher(self, query: str, params: dict = None):
        with self._driver.session(database=self.database) as session:
            result = session.run(query, params or {})
            return [r.data() for r in result]
