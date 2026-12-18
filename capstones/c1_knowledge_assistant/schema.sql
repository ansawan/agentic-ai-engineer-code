-- Capstone 1 starter schema (PostgreSQL + pgvector)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE tenants   (id text PRIMARY KEY, name text NOT NULL);
CREATE TABLE users     (id text PRIMARY KEY, tenant_id text REFERENCES tenants(id), groups text[] NOT NULL DEFAULT '{}');
CREATE TABLE documents (id text PRIMARY KEY, tenant_id text REFERENCES tenants(id), title text, source text,
                        content_hash text, updated_at timestamptz DEFAULT now());
CREATE TABLE chunks (
  id bigserial PRIMARY KEY,
  tenant_id text NOT NULL REFERENCES tenants(id),
  document_id text REFERENCES documents(id) ON DELETE CASCADE,
  content text NOT NULL, context_header text, source text, page int,
  allowed_groups text[] NOT NULL DEFAULT '{all}',
  embedding vector(384),
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(context_header,'') || ' ' || content)) STORED
);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (tsv);
CREATE INDEX ON chunks (tenant_id);

-- Vector search, ALWAYS filtered by tenant and permission groups
-- SELECT id, content, source, page FROM chunks
-- WHERE tenant_id = $1 AND allowed_groups && $2
-- ORDER BY embedding <=> $3 LIMIT 50;
