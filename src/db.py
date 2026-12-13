import psycopg
from pgvector.psycopg import register_vector
from src.config import settings


def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    register_vector(conn)
    return conn


def init_db() -> None:
    """Initialize pgvector extension, multi-tenant document_chunks table, and hybrid search indexes."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)

        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id BIGSERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'default',
                doc_name TEXT NOT NULL,
                page_number INT NOT NULL,
                chunk_index INT NOT NULL,
                chunk_type TEXT NOT NULL DEFAULT 'narrative',
                content TEXT NOT NULL,
                embedding vector({settings.embedding_dim}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                UNIQUE (tenant_id, doc_name, page_number, chunk_index)
            );
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_tenant_id
            ON document_chunks (tenant_id);
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON document_chunks USING hnsw (embedding vector_cosine_ops);
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
            ON document_chunks USING GIN (tsv);
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id BIGSERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'default',
                trace_id TEXT NOT NULL,
                query TEXT NOT NULL,
                cited_sources JSONB NOT NULL,
                latency_ms FLOAT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)