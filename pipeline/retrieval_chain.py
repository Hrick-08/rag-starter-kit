"""Retrieval chain setup step of the RAG pipeline"""

from langchain_openai import AzureChatOpenAI
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.prompts import ChatPromptTemplate


class RetrievalChain:
    """Manages the conversational retrieval chain."""
    
    def __init__(self, config, system_prompt=None):
        """
        Initialize the retrieval chain.
        
        Args:
            config: Config object with Azure OpenAI credentials
            system_prompt: Custom system prompt (optional)
        """
        self.config = config
        self.system_prompt = system_prompt or config.default_system_prompt
        self.llm = self._create_llm()
        self.qa_chain = None
    
    def _create_llm(self):
        """Create Azure OpenAI chat model."""
        return AzureChatOpenAI(
            azure_endpoint=self.config.openai_endpoint,
            api_key=self.config.openai_api_key,
            api_version=self.config.openai_api_version,
            deployment_name=self.config.chat_model_deployment,
            temperature=1,
        )
    
    def create_chain(self, retriever):
        """
        Create a conversational retrieval chain.
        
        Args:
            retriever: Retriever instance from vector store
            
        Returns:
            ConversationalRetrievalChain instance
        """
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
            verbose=False,
            combine_docs_chain_kwargs={
                "prompt": ChatPromptTemplate.from_messages([
                    ("system", self.system_prompt),
                    ("human", "Context: {context}\n\nQuestion: {question}")
                ])
            }
        )
        
        print("Retrieval chain created successfully!")
        return self.qa_chain
    
    def get_chain(self):
        """Return the retrieval chain instance."""
        return self.qa_chain
