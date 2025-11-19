"""Vector store management step of the RAG pipeline"""

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


class VectorStoreManager:
    """Manages the vector store for document embeddings."""
    
    def __init__(self, config, embeddings, collection_name="pdf_documents"):
        """
        Initialize the vector store manager.
        
        Args:
            config: Config object with Qdrant credentials
            embeddings: Embeddings instance
            collection_name: Name of the Qdrant collection
        """
        self.config = config
        self.embeddings = embeddings
        self.collection_name = collection_name
        
        self.qdrant_client = QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key,
        )
        
        self.vectorstore = None
    
    def create_vectorstore(self, chunks, force_recreate=True):
        """
        Create a vector store from document chunks.
        
        Args:
            chunks: List of chunked Document objects
            force_recreate: Whether to recreate the collection if it exists
            
        Returns:
            QdrantVectorStore instance
        """
        print(f"Creating vector store with {len(chunks)} chunks...")
        
        self.vectorstore = QdrantVectorStore.from_documents(
            chunks,
            self.embeddings,
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
            collection_name=self.collection_name,
            force_recreate=force_recreate,
        )
        
        print("Vector store created successfully!")
        return self.vectorstore
    
    def add_documents(self, chunks):
        """
        Add documents to an existing vector store.
        
        Args:
            chunks: List of chunked Document objects
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        
        self.vectorstore.add_documents(chunks)
        print(f"Added {len(chunks)} chunks to vector store")
    
    def get_vectorstore(self):
        """Return the vector store instance."""
        return self.vectorstore
    
    def get_retriever(self, k=3):
        """
        Get a retriever from the vector store.
        
        Args:
            k: Number of documents to retrieve
            
        Returns:
            Retriever instance
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
