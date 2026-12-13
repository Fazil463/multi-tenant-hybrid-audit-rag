from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql://audit_user:audit_password@localhost:5432/audit_rag_db"
    redis_url: str = "redis://localhost:6379/0"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    groq_api_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()