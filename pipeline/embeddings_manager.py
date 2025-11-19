"""Embeddings generation step of the RAG pipeline"""

from langchain_openai import AzureOpenAIEmbeddings


class EmbeddingsManager:
    """Manages the creation and configuration of embeddings."""
    
    def __init__(self, config):
        """
        Initialize the embeddings manager.
        
        Args:
            config: Config object with Azure OpenAI credentials
        """
        self.config = config
        self.embeddings = self._create_embeddings()
    
    def _create_embeddings(self):
        """Create Azure OpenAI embeddings instance."""
        return AzureOpenAIEmbeddings(
            azure_endpoint=self.config.embedding_endpoint,
            api_key=self.config.embedding_api_key,
            api_version=self.config.embedding_api_version,
            model=self.config.embedding_model,
        )
    
    def get_embeddings(self):
        """Return the embeddings instance."""
        return self.embeddings
