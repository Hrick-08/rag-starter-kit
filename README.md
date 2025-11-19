# RAG Pipeline Components

The pipeline folder contains modular components for building a Retrieval-Augmented Generation (RAG) system. Each component handles a specific step in the RAG pipeline.

---

## 📋 Pipeline Overview

The RAG pipeline follows these steps in order:

```
1. Configuration → 2. Document Loading → 3. Text Chunking → 4. Embeddings → 
5. Vector Store → 6. Retrieval Chain → 7. Query Handling
```

---

## 🔧 Components

### 1. **Config** (`config.py`)
**Purpose:** Manages all environment variables and configuration settings.

**When to use:** First step - initialize before any other component.

**Key features:**
- Loads environment variables from `.env` file
- Validates all required credentials
- Provides default system prompt

**Example:**
```python
from pipeline import Config

config = Config()
config.validate()  # Ensures all required env vars are set
```

**Environment variables required:**
- `OPENAI_ENDPOINT`, `OPENAI_API_KEY`, `OPENAI_API_VERSION`
- `CHAT_MODEL_DEPLOYMENT_NAME`
- `EMBEDDING_MODEL_ENDPOINT`, `EMBEDDING_MODEL_API_KEY`, `EMBEDDING_MODEL_API_VERSION`
- `EMBEDDING_MODEL`
- `QDRANT_ENDPOINT`, `QDRANT_API_KEY`

---

### 2. **DocumentLoader** (`document_loader.py`)
**Purpose:** Loads PDF documents into memory.

**When to use:** After configuration is set up.

**Key features:**
- Load single or multiple PDFs
- Returns LangChain Document objects
- Handles file validation

**Example:**
```python
from pipeline import DocumentLoader

# Load single PDF
documents = DocumentLoader.load_pdf("path/to/file.pdf")

# Load multiple PDFs
documents = DocumentLoader.load_multiple_pdfs([
    "file1.pdf",
    "file2.pdf"
])
```

---

### 3. **TextChunker** (`text_chunker.py`)
**Purpose:** Splits documents into smaller chunks for better retrieval.

**When to use:** After documents are loaded.

**Key features:**
- Configurable chunk size and overlap
- Uses RecursiveCharacterTextSplitter for smart splitting
- Preserves document metadata

**Example:**
```python
from pipeline import TextChunker

chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
chunks = chunker.split_documents(documents)
```

**Parameters:**
- `chunk_size`: Maximum characters per chunk (default: 1000)
- `chunk_overlap`: Overlapping characters between chunks (default: 200)

---

### 4. **EmbeddingsManager** (`embeddings_manager.py`)
**Purpose:** Creates and manages Azure OpenAI embeddings.

**When to use:** Before creating the vector store.

**Key features:**
- Initializes Azure OpenAI embeddings
- Uses configuration for credentials
- Reusable embeddings instance

**Example:**
```python
from pipeline import EmbeddingsManager

embeddings_mgr = EmbeddingsManager(config)
embeddings = embeddings_mgr.get_embeddings()
```

---

### 5. **VectorStoreManager** (`vector_store.py`)
**Purpose:** Manages Qdrant vector database for storing and retrieving embeddings.

**When to use:** After chunks and embeddings are ready.

**Key features:**
- Creates Qdrant collections
- Stores document embeddings
- Provides retriever for querying
- Supports adding documents to existing collections

**Example:**
```python
from pipeline import VectorStoreManager

vector_mgr = VectorStoreManager(
    config,
    embeddings,
    collection_name="pdf_documents"
)

# Create new vector store
vectorstore = vector_mgr.create_vectorstore(chunks, force_recreate=True)

# Get retriever for querying
retriever = vector_mgr.get_retriever(k=3)  # Returns top 3 results
```

**Parameters:**
- `force_recreate=True`: Deletes existing collection and creates new one
- `force_recreate=False`: Appends to existing collection
- `k`: Number of documents to retrieve per query

---

### 6. **RetrievalChain** (`retrieval_chain.py`)
**Purpose:** Sets up the conversational retrieval chain with LLM.

**When to use:** After vector store and retriever are ready.

**Key features:**
- Initializes Azure OpenAI chat model
- Creates conversational retrieval chain
- Supports custom system prompts
- Returns source documents with answers

**Example:**
```python
from pipeline import RetrievalChain

retrieval_chain = RetrievalChain(
    config,
    system_prompt="You are a helpful assistant..."
)

qa_chain = retrieval_chain.create_chain(retriever)
```

---

### 7. **QueryHandler** (`query_handler.py`)
**Purpose:** Handles user queries and maintains chat history.

**When to use:** Final step - for interactive querying.

**Key features:**
- Processes user questions
- Maintains conversation history
- Returns answers with source documents
- Chat history reset functionality

**Example:**
```python
from pipeline import QueryHandler

query_handler = QueryHandler(qa_chain)

# Ask a question
answer, sources = query_handler.query("What is the main topic?")

# Reset conversation
query_handler.reset_chat_history()
```

---

## 🚀 Complete Pipeline Example

Here's how to use all components together:

```python
from pipeline import (
    Config,
    DocumentLoader,
    TextChunker,
    EmbeddingsManager,
    VectorStoreManager,
    RetrievalChain,
    QueryHandler
)

# Step 1: Initialize configuration
config = Config()
config.validate()

# Step 2: Load documents
documents = DocumentLoader.load_pdf("document.pdf")

# Step 3: Chunk text
chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
chunks = chunker.split_documents(documents)

# Step 4: Create embeddings
embeddings_mgr = EmbeddingsManager(config)
embeddings = embeddings_mgr.get_embeddings()

# Step 5: Create vector store
vector_mgr = VectorStoreManager(config, embeddings, "my_collection")
vectorstore = vector_mgr.create_vectorstore(chunks)
retriever = vector_mgr.get_retriever(k=3)

# Step 6: Create retrieval chain
retrieval_chain = RetrievalChain(config, system_prompt="Custom prompt...")
qa_chain = retrieval_chain.create_chain(retriever)

# Step 7: Handle queries
query_handler = QueryHandler(qa_chain)
answer, sources = query_handler.query("Your question here?")

print(f"Answer: {answer}")
for i, doc in enumerate(sources, 1):
    print(f"\nSource {i}: {doc.page_content[:100]}...")
```

---

## 📊 Pipeline Flow Diagram

```
┌──────────────┐
│   Config     │ ← Load environment variables
└──────┬───────┘
       │
       ▼
┌──────────────┐
│DocumentLoader│ ← Load PDF files
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ TextChunker  │ ← Split into chunks
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Embeddings   │ ← Generate embeddings
│   Manager    │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ VectorStore  │ ← Store in Qdrant
│   Manager    │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Retrieval    │ ← Setup QA chain
│    Chain     │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│Query Handler │ ← Process queries
└──────────────┘
```

---

## 🔄 Multi-PDF Support

To add multiple PDFs to the same collection:

```python
# First PDF - create new collection
vectorstore = vector_mgr.create_vectorstore(chunks1, force_recreate=True)

# Additional PDFs - append to existing collection
documents2 = DocumentLoader.load_pdf("second.pdf")
chunks2 = chunker.split_documents(documents2)
vector_mgr.add_documents(chunks2)  # Appends to existing collection
```

---

## 🛠️ Customization Options

### Custom Chunk Sizes
```python
# For technical documents with code
chunker = TextChunker(chunk_size=1500, chunk_overlap=300)

# For simple text
chunker = TextChunker(chunk_size=800, chunk_overlap=100)
```

### Custom System Prompts
```python
custom_prompt = """You are an expert legal assistant.
Analyze contracts and provide detailed explanations.
Always cite specific clauses and page numbers."""

retrieval_chain = RetrievalChain(config, system_prompt=custom_prompt)
```

### Retrieval Parameters
```python
# Retrieve more context
retriever = vector_mgr.get_retriever(k=5)  # Top 5 results

# Retrieve less for faster responses
retriever = vector_mgr.get_retriever(k=2)  # Top 2 results
```

---

## 📝 Notes

- **Order matters**: Follow the pipeline steps in sequence
- **Reusability**: Components can be reused across multiple documents
- **Thread safety**: Create separate instances for concurrent operations
- **Error handling**: All components raise descriptive exceptions
- **Metadata**: Document metadata (page numbers, filenames) is preserved throughout

---

## 🔗 Related Files

- `../rag_agent_refactored.py` - Complete implementation using these components
- `../.env` - Environment configuration file
- `../requirements.txt` - Required Python packages
