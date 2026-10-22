"""Neo4j 접속 (Query API, HTTP). 추가 패키지 없이 requests 로 보낸다.

비밀번호는 .env 의 NEO4J_DB_PASSWORD 에서 읽는다. 코드에 적지 않는다.
주소·사용자·DB 이름은 환경 변수로 바꿀 수 있다 (기본: 127.0.0.1:7474, neo4j, neo4j).
"""
import os

import requests
from dotenv import load_dotenv

from pipeline.common import ROOT

load_dotenv(ROOT / ".env")

URL = os.environ.get("NEO4J_HTTP_URL", "http://127.0.0.1:7474")
USER = os.environ.get("NEO4J_USER", "neo4j")
DB = os.environ.get("NEO4J_DATABASE", "neo4j")


def run(statement, **params):
    """Cypher 한 문장 실행 -> 행 목록 [{열: 값}]"""
    r = requests.post(
        f"{URL}/db/{DB}/query/v2",
        json={"statement": statement, "parameters": params},
        auth=(USER, os.environ["NEO4J_DB_PASSWORD"]),
        timeout=600,
    )
    body = r.json()
    if r.status_code >= 400 or body.get("errors"):
        raise RuntimeError(f"Neo4j 오류: {body.get('errors') or r.text[:500]}")
    data = body.get("data", {})
    cols = data.get("fields", [])
    return [dict(zip(cols, row)) for row in data.get("values", [])]
