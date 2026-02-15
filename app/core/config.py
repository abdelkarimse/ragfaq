import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # NVIDIA API Configuration
    nvidia_api_key: str = os.environ.get("NVIDIA_API_KEY", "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")
    use_mock_embeddings: bool = os.environ.get("USE_MOCK_EMBEDDINGS", "false").lower() == "true"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    
    # NVIDIA Models
    nvidia_embedding_model: str = "nvidia/llama-3.2-nemoretriever-300m-embed-v2"
    nvidia_generation_model: str = "openai/gpt-oss-120b"  


settings = Settings()


settings = Settings()
