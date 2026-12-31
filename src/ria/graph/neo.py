from functools import lru_cache
from neo4j import GraphDatabase
from ria.config import NEO4J_PASSWORD, NEO4J_URI

@lru_cache(maxsize=1)
def driver():
    return GraphDatabase.driver(NEO4J_URI, auth=("neo4j", NEO4J_PASSWORD))

def run(cypher: str, **params) -> list[dict]:
    return [r.data() for r in driver().execute_query(cypher, params).records]