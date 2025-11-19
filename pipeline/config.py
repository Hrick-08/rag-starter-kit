"""Configuration management for RAG pipeline"""

import os
import dotenv


class Config:
    """Manages all configuration and environment variables for the RAG pipeline."""
    
    def __init__(self):
        """Load environment variables and set up configuration."""
        dotenv.load_dotenv()
        
        # Azure OpenAI Chat Configuration
        self.openai_endpoint = os.getenv("OPENAI_ENDPOINT")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.openai_api_version = os.getenv("OPENAI_API_VERSION")
        self.chat_model_deployment = os.getenv("CHAT_MODEL_DEPLOYMENT_NAME")
        
        # Azure OpenAI Embeddings Configuration
        self.embedding_endpoint = os.getenv("EMBEDDING_MODEL_ENDPOINT")
        self.embedding_api_key = os.getenv("EMBEDDING_MODEL_API_KEY")
        self.embedding_api_version = os.getenv("EMBEDDING_MODEL_API_VERSION")
        self.embedding_model = os.getenv("EMBEDDING_MODEL")
        
        # Qdrant Configuration
        self.qdrant_url = os.getenv("QDRANT_ENDPOINT")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")
        
        # Default System Prompt
        self.default_system_prompt = """You are a helpful AI assistant that answers questions based on the provided PDF documents. 
Always base your answers on the context provided. If you cannot find the answer in the context, say so.
Be concise and accurate."""
    
    def validate(self):
        """Validate that all required configuration is present."""
        required_vars = [
            ("OPENAI_ENDPOINT", self.openai_endpoint),
            ("OPENAI_API_KEY", self.openai_api_key),
            ("OPENAI_API_VERSION", self.openai_api_version),
            ("CHAT_MODEL_DEPLOYMENT_NAME", self.chat_model_deployment),
            ("EMBEDDING_MODEL_ENDPOINT", self.embedding_endpoint),
            ("EMBEDDING_MODEL_API_KEY", self.embedding_api_key),
            ("EMBEDDING_MODEL_API_VERSION", self.embedding_api_version),
            ("EMBEDDING_MODEL", self.embedding_model),
            ("QDRANT_ENDPOINT", self.qdrant_url),
            ("QDRANT_API_KEY", self.qdrant_api_key),
        ]
        
        missing = [name for name, value in required_vars if not value]
        
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
        
        return True
