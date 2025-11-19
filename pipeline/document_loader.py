"""Document loading step of the RAG pipeline"""

import os
from langchain_community.document_loaders import PyPDFLoader


class DocumentLoader:
    """Handles loading documents from various sources."""
    
    @staticmethod
    def load_pdf(pdf_path):
        """
        Load a PDF document.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of Document objects
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        print(f"Loading PDF: {pdf_path}")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages from PDF")
        
        return documents
    
    @staticmethod
    def load_multiple_pdfs(pdf_paths):
        """
        Load multiple PDF documents.
        
        Args:
            pdf_paths: List of paths to PDF files
            
        Returns:
            List of all Document objects from all PDFs
        """
        all_documents = []
        for pdf_path in pdf_paths:
            documents = DocumentLoader.load_pdf(pdf_path)
            all_documents.extend(documents)
        
        return all_documents
