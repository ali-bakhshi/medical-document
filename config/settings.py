import logging
from pydantic_settings import BaseSettings
from pydantic import Field, ConfigDict
from typing import Optional
from functools import lru_cache

class Settings(BaseSettings):
    """Application settings with validation"""

    # Azure Document Intelligence
    document_intelligence_endpoint: str = Field(
        ..., alias="DOCUMENT_INTELLIGENCE_ENDPOINT", description="Document intelligence endpoint URL"
    )

    # Azure OpenAI
    azure_openai_endpoint: str = Field(
        ..., alias="AZURE_OPENAI_ENDPOINT", description="Azure OpenAI endpoint URL"
    )
    azure_openai_api_version: str = Field(
        "2024-05-01-preview", alias="AZURE_OPENAI_API_VERSION", description="Azure OpenAI API version"
    )
    azure_openai_deployment: str = Field(
        "med-doc-gpt-4.1", alias="AZURE_OPENAI_DEPLOYMENT", description="Azure OpenAI deployment name"
    )

    # Azure Blob Storage
    blob_storage_endpoint: str = Field(
        ..., alias="BLOB_STORAGE_ENDPOINT", description="Azure Blob Storage endpoint URL"
    )
    storage_account_name: str = Field(
        ..., alias="STORAGE_ACCOUNT_NAME", description="Storage account name"
    )
    ingestion_container: str = Field(
        "files", alias="INGESTION_CONTAINER", description="Container for ingestion files"
    )
    extraction_container: str = Field(
        "content", alias="EXTRACTION_CONTAINER", description="Container for extracted content"
    )
    output_container: str = Field(
        "outputs", alias="OUTPUT_CONTAINER", description="Container for output files"
    )

    # Service Bus (if needed)
    asb_client_id: Optional[str] = Field(
        None, alias="ASB_CLIENT_ID", description="Azure Service Bus client ID"
    )
    asb_client_secret: Optional[str] = Field(
        None, alias="ASB_CLIENT_SECRET", description="Azure Service Bus client secret"
    )

    # Processing Settings
    pages_per_request: int = Field(
        100, alias="PAGES_PER_REQUEST", description="Number of pages per request"
    )
    pages_per_chunk: int = Field(
        50, alias="PAGES_PER_CHUNK", description="Number of pages per chunk"
    )
    max_parsing_retries: int = Field(
        3, alias="MAX_PARSING_RETRIES", description="Maximum parsing retries"
    )

    # LLM Settings
    llm_temperature: float = Field(
        0.0, alias="LLM_TEMPERATURE", description="LLM temperature setting"
    )
    llm_max_tokens: int = Field(
        16000, alias="LLM_MAX_TOKENS", description="Maximum tokens for LLM"
    )

    # API Settings
    api_host: str = Field(
        "0.0.0.0", alias="API_HOST", description="API host address"
    )
    api_port: int = Field(
        8000, alias="API_PORT", description="API port number"
    )
    api_workers: int = Field(
        4, alias="API_WORKERS", description="Number of API workers"
    )

    # Deduplication Settings
    # Caching configuration
    dedup_enable_cache: bool = Field(True, alias="DEDUP_ENABLE_CACHE")
    dedup_cache_ttl_hours: int = Field(24, alias="DEDUP_CACHE_TTL_HOURS")
    dedup_cache_max_size: int = Field(1000, alias="DEDUP_CACHE_MAX_SIZE")

    # Validation configuration
    dedup_enable_validation: bool = Field(True, alias="DEDUP_ENABLE_VALIDATION")

    # Confidence thresholds
    dedup_confidence_threshold: float = Field(0.7, alias="DEDUP_CONFIDENCE_THRESHOLD")
    dedup_high_confidence_threshold: float = Field(0.8, alias="DEDUP_HIGH_CONFIDENCE_THRESHOLD")
    dedup_low_confidence_threshold: float = Field(0.5, alias="DEDUP_LOW_CONFIDENCE_THRESHOLD")

    # Performance settings
    dedup_progress_log_interval: int = Field(100, alias="DEDUP_PROGRESS_LOG_INTERVAL")  # Log every N comparisons

    # Prompt versioning
    dedup_prompt_version: str = Field("2.0.0", alias="DEDUP_PROMPT_VERSION")
    prompts_directory: str = Field("config/prompts", alias="PROMPTS_DIRECTORY")

    # Feature flags
    dedup_structured_output: bool = Field(True, alias="DEDUP_STRUCTURED_OUTPUT") # Always enabled in new version
    dedup_performance_monitoring: bool = Field(True, alias="DEDUP_PERFORMANCE_MONITORING")

    # Feature Flags
    enable_pii_redaction: bool = Field(
        False, alias="ENABLE_PII_REDACTION", description="Enable PII redaction feature"
    )
    enable_fraud_validation: bool = Field(
        False, alias="ENABLE_FRAUD_VALIDATION", description="Enable fraud validation feature"
    )

    # ✅ New Pydantic v2 Config
    model_config = ConfigDict(
        validate_by_name=True,
        env_file=".env",
        case_sensitive=True
    )


@lru_cache()
def get_settings() -> Settings:
    """Get validated settings instance."""
    try:
        return Settings()
    except Exception as e:
        logging.error("Configuration error: %s", e)
        raise


class DeduplicationSettingsHelper:
    """Helper class to get deduplication-specific configuration"""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    def get_deduplicator_params(self) -> dict:
        """Get parameters for ReActPractitionerDeduplicator initialization"""
        return {
            "enable_cache": self.settings.dedup_enable_cache,
            "cache_ttl_hours": self.settings.dedup_cache_ttl_hours,
            "confidence_threshold": self.settings.dedup_confidence_threshold,
            "enable_validation": self.settings.dedup_enable_validation,
        }

    def get_cache_config(self) -> dict:
        """Get cache configuration"""
        return {
            "ttl_hours": self.settings.dedup_cache_ttl_hours,
            "max_size": self.settings.dedup_cache_max_size,
        }

    def get_thresholds(self) -> dict:
        """Get confidence thresholds"""
        return {
            "default": self.settings.dedup_confidence_threshold,
            "high": self.settings.dedup_high_confidence_threshold,
            "low": self.settings.dedup_low_confidence_threshold,
        }

settings = get_settings()
print(settings.azure_openai_endpoint)