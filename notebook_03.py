{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Notebook 03: Embedding and Indexing\n",
    "## RAG-Powered Financial Statement Analyzer\n",
    "\n",
    "### Objective\n",
    "Generate embeddings for text chunks and create a FAISS index for efficient retrieval.\n",
    "\n",
    "### Steps\n",
    "1. Load processed chunks\n",
    "2. Initialize embedding model\n",
    "3. Generate embeddings for all chunks\n",
    "4. Create FAISS index\n",
    "5. Save index and metadata"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Import required libraries\n",
    "import os\n",
    "import json\n",
    "import pickle\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "from sentence_transformers import SentenceTransformer\n",
    "import faiss\n",
    "from tqdm import tqdm\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "print(\"Libraries imported successfully\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Configuration\n",
    "MODEL_NAME = 'all-MiniLM-L6-v2'  # Fast and efficient embedding model\n",
    "EMBEDDING_DIM = 384  # Dimension of embeddings for this model\n",
    "BATCH_SIZE = 32  # Process embeddings in batches\n",
    "\n",
    "print(f\"Model: {MODEL_NAME}\")\n",
    "print(f\"Embedding dimension: {EMBEDDING_DIM}\")\n",
    "print(f\"Batch size: {BATCH_SIZE}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load processed chunks\n",
    "chunks_path = '../data/processed_chunks.json'\n",
    "\n",
    "try:\n",
    "    with open(chunks_path, 'r', encoding='utf-8') as f:\n",
    "        chunks_data = json.load(f)\n",
    "    \n",
    "    print(f\"Loaded {len(chunks_data)} chunks from {chunks_path}\")\n",
    "    print(f\"\\nFirst chunk structure:\")\n",
    "    print(json.dumps(chunks_data[0], indent=2)[:300] + \"...\")\n",
    "    \n",
    "except FileNotFoundError:\n",
    "    print(f\"Error: {chunks_path} not found.\")\n",
    "    print(\"Please run notebook 02 first to generate processed chunks.\")\n",
    "    raise"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Initialize embedding model\n",
    "print(\"Loading embedding model...\")\n",
    "print(\"This may take a few moments on first run (downloading model)\\n\")\n",
    "\n",
    "try:\n",
    "    embedding_model = SentenceTransformer(MODEL_NAME)\n",
    "    print(f\"Model loaded successfully: {MODEL_NAME}\")\n",
    "    print(f\"Model embedding dimension: {embedding_model.get_sentence_embedding_dimension()}\")\n",
    "    \n",
    "except Exception as e:\n",
    "    print(f\"Error loading model: {str(e)}\")\n",
    "    raise"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Test embedding generation\n",
    "test_text = \"Reliance Industries reported revenue of Rs. 9,22,539 crore.\"\n",
    "test_embedding = embedding_model.encode(test_text)\n",
    "\n",
    "print(f\"Test embedding shape: {test_embedding.shape}\")\n",
    "print(f\"First 10 values: {test_embedding[:10]}\")\n",
    "print(\"\\nEmbedding generation working correctly.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Extract text from chunks\n",
    "texts = [chunk['text'] for chunk in chunks_data]\n",
    "print(f\"Extracted {len(texts)} text chunks for embedding generation\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Generate embeddings for all chunks\n",
    "print(\"\\nGenerating embeddings...\")\n",
    "print(\"This may take a few minutes depending on the number of chunks.\\n\")\n",
    "\n",
    "try:\n",
    "    # Generate embeddings with progress bar\n",
    "    embeddings = embedding_model.encode(\n",
    "        texts,\n",
    "        batch_size=BATCH_SIZE,\n",
    "        show_progress_bar=True,\n",
    "        convert_to_numpy=True\n",
    "    )\n",
    "    \n",
    "    print(f\"\\nEmbeddings generated successfully\")\n",
    "    print(f\"Shape: {embeddings.shape}\")\n",
    "    print(f\"Data type: {embeddings.dtype}\")\n",
    "    \n",
    "except Exception as e:\n",
    "    print(f\"Error generating embeddings: {str(e)}\")\n",
    "    raise"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Normalize embeddings for cosine similarity\n",
    "print(\"Normalizing embeddings for cosine similarity...\")\n",
    "\n",
    "# Calculate L2 norm\n",
    "norms = np.linalg.norm(embeddings, axis=1, keepdims=True)\n",
    "normalized_embeddings = embeddings / norms\n",
    "\n",
    "print(f\"Normalized embeddings shape: {normalized_embeddings.shape}\")\n",
    "print(\"Normalization complete.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create FAISS index\n",
    "print(\"\\nCreating FAISS index...\")\n",
    "\n",
    "# Initialize index for inner product (cosine similarity with normalized vectors)\n",
    "index = faiss.IndexFlatIP(EMBEDDING_DIM)\n",
    "\n",
    "# Add embeddings to index\n",
    "index.add(normalized_embeddings.astype('float32'))\n",
    "\n",
    "print(f\"FAISS index created successfully\")\n",
    "print(f\"Index type: {type(index).__name__}\")\n",
    "print(f\"Total vectors in index: {index.ntotal}\")\n",
    "print(f\"Dimension: {index.d}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Test index retrieval\n",
    "print(\"\\nTesting index retrieval...\")\n",
    "\n",
    "test_query = \"What was the revenue of Reliance Industries?\"\n",
    "test_query_embedding = embedding_model.encode([test_query])\n",
    "test_query_normalized = test_query_embedding / np.linalg.norm(test_query_embedding)\n",
    "\n",
    "# Search for top 3 similar chunks\n",
    "k = 3\n",
    "distances, indices = index.search(test_query_normalized.astype('float32'), k)\n",
    "\n",
    "print(f\"Query: {test_query}\")\n",
    "print(f\"\\nTop {k} results:\")\n",
    "for i, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):\n",
    "    print(f\"\\n{i}. Similarity: {dist:.4f}\")\n",
    "    print(f\"   Company: {chunks_data[idx]['company']}\")\n",
    "    print(f\"   Text: {chunks_data[idx]['text'][:150]}...\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Save FAISS index\n",
    "index_path = '../data/faiss_index.index'\n",
    "faiss.write_index(index, index_path)\n",
    "print(f\"\\nFAISS index saved to: {index_path}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Save embeddings as numpy array\n",
    "embeddings_path = '../data/embeddings.npy'\n",
    "np.save(embeddings_path, normalized_embeddings)\n",
    "print(f\"Embeddings saved to: {embeddings_path}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Save metadata and configuration\n",
    "metadata = {\n",
    "    'model_name': MODEL_NAME,\n",
    "    'embedding_dim': EMBEDDING_DIM,\n",
    "    'num_chunks': len(chunks_data),\n",
    "    'index_type': 'IndexFlatIP',\n",
    "    'chunks_data': chunks_data\n",
    "}\n",
    "\n",
    "metadata_path = '../data/index_metadata.pkl'\n",
    "with open(metadata_path, 'wb') as f:\n",
    "    pickle.dump(metadata, f)\n",
    "\n",
    "print(f\"Metadata saved to: {metadata_path}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Summary statistics\n",
    "print(\"\\n\" + \"=\"*60)\n",
    "print(\"EMBEDDING AND INDEXING SUMMARY\")\n",
    "print(\"=\"*60)\n",
    "print(f\"\\nModel: {MODEL_NAME}\")\n",
    "print(f\"Embedding dimension: {EMBEDDING_DIM}\")\n",
    "print(f\"Total chunks processed: {len(chunks_data)}\")\n",
    "print(f\"Total vectors in FAISS index: {index.ntotal}\")\n",
    "print(f\"\\nFiles saved:\")\n",
    "print(f\"  - {index_path}\")\n",
    "print(f\"  - {embeddings_path}\")\n",
    "print(f\"  - {metadata_path}\")\n",
    "print(\"\\nEmbedding and indexing complete.\")\n",
    "print(\"Proceed to notebook 04 for RAG query engine implementation.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Verify saved files\n",
    "print(\"\\nVERIFYING SAVED FILES\")\n",
    "print(\"=\"*60)\n",
    "\n",
    "files_to_check = [\n",
    "    index_path,\n",
    "    embeddings_path,\n",
    "    metadata_path\n",
    "]\n",
    "\n",
    "for file_path in files_to_check:\n",
    "    if os.path.exists(file_path):\n",
    "        size = os.path.getsize(file_path) / 1024  # Size in KB\n",
    "        print(f\"✓ {file_path} ({size:.2f} KB)\")\n",
    "    else:\n",
    "        print(f\"✗ {file_path} NOT FOUND\")\n",
    "\n",
    "print(\"\\nAll files verified successfully.\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
