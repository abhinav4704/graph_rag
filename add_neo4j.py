
import json
from neo4j import GraphDatabase


class Neo4jGraphLoader:

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
    ):
        self.driver = GraphDatabase.driver(
            uri,
            auth=(username, password)
        )

    def close(self):
        self.driver.close()

    def clear_database(self):

        with self.driver.session() as session:

            session.run(
                """
                MATCH (n)
                DETACH DELETE n
                """
            )

    def create_constraints(self):

        with self.driver.session() as session:

            session.run(
                """
                CREATE CONSTRAINT entity_name_unique
                IF NOT EXISTS
                FOR (e:Entity)
                REQUIRE e.name IS UNIQUE
                """
            )

    def load_graph(
        self,
        graph_path: str,
    ):

        with open(
            graph_path,
            "r",
            encoding="utf-8"
        ) as f:

            graph = json.load(f)

        entities = graph["entities"]
        relationships = graph["relationships"]

        print(
            f"Loading {len(entities)} entities..."
        )

        self._load_entities(
            entities
        )

        print(
            f"Loading {len(relationships)} relationships..."
        )

        self._load_relationships(
            relationships
        )

    def _load_entities(
        self,
        entities,
    ):

        query = """
        MERGE (e:Entity {
            name: $name
        })

        SET
            e.type = $type,
            e.aliases = $aliases,
            e.chunk_ids = $chunk_ids,
            e.page_nos = $page_nos,
            e.source_documents = $source_documents
        """

        with self.driver.session() as session:

            for entity in entities:

                session.run(
                    query,
                    name=entity["name"],
                    type=entity.get(
                        "type",
                        ""
                    ),
                    aliases=entity.get(
                        "aliases",
                        []
                    ),
                    chunk_ids=entity.get(
                        "chunk_ids",
                        []
                    ),
                    page_nos=entity.get(
                        "page_nos",
                        []
                    ),
                    source_documents=entity.get(
                        "source_documents",
                        []
                    ),
                )

    def _load_relationships(
        self,
        relationships,
    ):

        with self.driver.session() as session:

            for rel in relationships:

                import re

                relationship_type = (
                    rel["relationship"]
                    .upper()
                )

                relationship_type = re.sub(
                    r"[^A-Z0-9_]",
                    "_",
                    relationship_type
                )

                relationship_type = re.sub(
                    r"_+",
                    "_",
                    relationship_type
                )

                relationship_type = relationship_type.strip("_")

                query = f"""
                MATCH (a:Entity {{
                    name: $source
                }})

                MATCH (b:Entity {{
                    name: $target
                }})

                MERGE (a)-[r:{relationship_type}]->(b)

                SET
                    r.chunk_ids = $chunk_ids,
                    r.page_nos = $page_nos,
                    r.source_documents = $source_documents
                """

                session.run(
                    query,
                    source=rel["source"],
                    target=rel["target"],
                    chunk_ids=rel.get(
                        "chunk_ids",
                        []
                    ),
                    page_nos=rel.get(
                        "page_nos",
                        []
                    ),
                    source_documents=rel.get(
                        "source_documents",
                        []
                    ),
                )