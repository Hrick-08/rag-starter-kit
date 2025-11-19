import os
from pipeline import (
    Config,
    DocumentLoader,
    TextChunker,
    EmbeddingsManager,
    VectorStoreManager,
    RetrievalChain,
    QueryHandler
)
from langchain_qdrant import QdrantVectorStore


class ChatAgent:
    """Agent that can load data once and chat multiple times."""
    
    def __init__(self, collection_name="my_collection"):
        """Initialize the agent with configuration."""
        self.collection_name = collection_name
        
        # Step 1: Initialize configuration
        self.config = Config()
        self.config.validate()
        
        # Step 4: Create embeddings
        embeddings_mgr = EmbeddingsManager(self.config)
        self.embeddings = embeddings_mgr.get_embeddings()
        
        self.query_handler = None
    
    def load_data(self, pdf_path):
        """Load PDF data into Qdrant (one-time operation)."""
        print("Loading data into Qdrant...")
        
        # Step 2: Load documents
        documents = DocumentLoader.load_pdf(pdf_path)
        
        # Step 3: Chunk text
        chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
        chunks = chunker.split_documents(documents)
        
        # Step 5: Create vector store
        vector_mgr = VectorStoreManager(self.config, self.embeddings, self.collection_name)
        vectorstore = vector_mgr.create_vectorstore(chunks, force_recreate=True)
        retriever = vector_mgr.get_retriever(k=3)
        
        # Step 6: Create retrieval chain
        retrieval_chain = RetrievalChain(self.config)
        qa_chain = retrieval_chain.create_chain(retriever)
        
        # Step 7: Initialize query handler
        self.query_handler = QueryHandler(qa_chain)
        
        print("Data loaded successfully! You can now chat.\n")
    
    def connect_to_existing(self):
        """Connect to existing Qdrant collection (fast startup)."""
        print("Connecting to existing Qdrant collection...")
        
        # Connect to existing vector store
        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=self.embeddings,
            collection_name=self.collection_name,
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
        )
        
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # Create retrieval chain
        retrieval_chain = RetrievalChain(self.config)
        qa_chain = retrieval_chain.create_chain(retriever)
        
        # Initialize query handler
        self.query_handler = QueryHandler(qa_chain)
        
        print("Connected successfully! You can now chat.\n")
    
    def chat(self, question):
        """Ask a question."""
        if not self.query_handler:
            return "Please load data or connect to existing collection first."
        
        answer, sources = self.query_handler.query(question)
        return answer, sources
    
    def reset(self):
        """Reset chat history."""
        if self.query_handler:
            self.query_handler.reset_chat_history()


def main():
    """Main chat interface."""
    agent = ChatAgent(collection_name="my_collection")
    
    print("=" * 60)
    print("RAG Chat Agent")
    print("=" * 60)
    print("\nOptions:")
    print("1. Load new PDF (will recreate collection)")
    print("2. Connect to existing collection (fast)")
    print("=" * 60)
    
    choice = input("\nChoose option (1 or 2): ").strip()
    
    if choice == "1":
        pdf_path = input("Enter PDF path: ").strip().strip('"')
        if not os.path.exists(pdf_path):
            print(f"Error: File not found at {pdf_path}")
            return
        agent.load_data(pdf_path)
    elif choice == "2":
        try:
            agent.connect_to_existing()
        except Exception as e:
            print(f"Error connecting to collection: {e}")
            print("Try option 1 to load data first.")
            return
    else:
        print("Invalid option")
        return
    
    # Chat loop
    print("=" * 60)
    print("Chat with your documents!")
    print("Commands: 'quit' to exit, 'reset' to clear history")
    print("=" * 60 + "\n")
    
    while True:
        question = input("You: ").strip()
        
        if not question:
            continue
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if question.lower() == 'reset':
            agent.reset()
            continue
        
        # Get answer
        try:
            answer, sources = agent.chat(question)
            print(f"\nAI: {answer}\n")
            
            # Optionally show sources
            show_sources = input("Show sources? (y/n): ").strip().lower()
            if show_sources == 'y':
                print("\nSources:")
                for i, doc in enumerate(sources, 1):
                    print(f"\n--- Source {i} ---")
                    print(f"Page: {doc.metadata.get('page', 'Unknown')}")
                    print(f"Content: {doc.page_content[:200]}...")
            
            print()
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()