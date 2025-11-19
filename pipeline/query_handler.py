"""Query handling step of the RAG pipeline"""


class QueryHandler:
    """Handles querying the RAG system and managing chat history."""
    
    def __init__(self, qa_chain):
        """
        Initialize the query handler.
        
        Args:
            qa_chain: ConversationalRetrievalChain instance
        """
        self.qa_chain = qa_chain
        self.chat_history = []
    
    def query(self, question):
        """
        Query the RAG system with a question.
        
        Args:
            question: User's question
            
        Returns:
            Tuple of (answer, source_documents)
        """
        if not self.qa_chain:
            raise ValueError("QA chain not initialized")
        
        # Get response from the chain
        result = self.qa_chain.invoke({
            "question": question,
            "chat_history": self.chat_history
        })
        
        # Update chat history
        self.chat_history.append((question, result["answer"]))
        
        return result["answer"], result["source_documents"]
    
    def reset_chat_history(self):
        """Clear the chat history."""
        self.chat_history = []
        print("Chat history cleared.")
    
    def get_chat_history(self):
        """Return the chat history."""
        return self.chat_history
