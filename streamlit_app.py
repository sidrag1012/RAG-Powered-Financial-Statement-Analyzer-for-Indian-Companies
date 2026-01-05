"""
RAG-Powered Financial Statement Analyzer
Streamlit Application

This application provides an interactive interface for querying
financial statements of Indian companies using RAG technology.
"""

import os
import sys
import pickle
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from typing import List, Dict

# Set page configuration
st.set_page_config(
    page_title="Financial Statement Analyzer",
    page_icon="📊",
    layout="wide"
)

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)


class RAGQueryEngine:
    """
    Retrieval-Augmented Generation Query Engine for financial statements.
    """
    
    def __init__(self, index, embedding_model, chunks_data, top_k=5, threshold=0.3):
        """Initialize RAG query engine."""
        self.index = index
        self.embedding_model = embedding_model
        self.chunks_data = chunks_data
        self.top_k = top_k
        self.threshold = threshold
    
    def retrieve(self, query: str) -> List[Dict]:
        """Retrieve relevant chunks for a query."""
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Normalize for cosine similarity
        query_normalized = query_embedding / np.linalg.norm(query_embedding)
        
        # Search index
        distances, indices = self.index.search(
            query_normalized.astype('float32'), 
            self.top_k
        )
        
        # Filter results by threshold
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if dist >= self.threshold:
                chunk = self.chunks_data[idx].copy()
                chunk['similarity_score'] = float(dist)
                results.append(chunk)
        
        return results
    
    def generate_answer(self, query: str, retrieved_chunks: List[Dict]) -> str:
        """Generate answer from retrieved chunks."""
        if not retrieved_chunks:
            return "I could not find relevant information in the financial statements to answer your question."
        
        # Build context
        companies = set()
        answer_parts = []
        answer_parts.append("Based on the financial statement analysis:\n")
        
        for chunk in retrieved_chunks[:2]:
            companies.add(chunk['company'])
            text = chunk['text']
            answer_parts.append(f"- {text[:300]}...")
        
        answer_parts.append(
            f"\n[Confidence Note: Answer generated from {', '.join(companies)} "
            f"document context with {len(retrieved_chunks)} relevant sources.]"
        )
        
        return "\n".join(answer_parts)
    
    def query(self, question: str) -> Dict:
        """Complete RAG pipeline: retrieve and generate answer."""
        retrieved_chunks = self.retrieve(question)
        answer = self.generate_answer(question, retrieved_chunks)
        
        return {
            'question': question,
            'answer': answer,
            'retrieved_chunks': retrieved_chunks,
            'num_sources': len(retrieved_chunks)
        }


@st.cache_resource
def load_rag_system():
    """Load RAG system components with caching."""
    try:
        # Define paths
        data_dir = os.path.join(project_root, 'data')
        index_path = os.path.join(data_dir, 'faiss_index.index')
        metadata_path = os.path.join(data_dir, 'index_metadata.pkl')
        
        # Load FAISS index
        index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        chunks_data = metadata['chunks_data']
        model_name = metadata['model_name']
        
        # Load embedding model
        embedding_model = SentenceTransformer(model_name)
        
        # Initialize RAG engine
        rag_engine = RAGQueryEngine(
            index=index,
            embedding_model=embedding_model,
            chunks_data=chunks_data,
            top_k=5,
            threshold=0.3
        )
        
        return rag_engine, len(chunks_data)
    
    except Exception as e:
        st.error(f"Error loading RAG system: {str(e)}")
        st.info("Please ensure you have run all notebooks (01-04) before starting the app.")
        return None, 0


def main():
    """Main application function."""
    
    # Header
    st.title("📊 RAG-Powered Financial Statement Analyzer")
    st.markdown("### Analyze Indian Company Financial Statements with AI")
    st.markdown("---")
    
    # Load RAG system
    rag_engine, num_chunks = load_rag_system()
    
    if rag_engine is None:
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This application uses Retrieval-Augmented Generation (RAG) to answer 
        questions about Indian company financial statements.
        
        **Features:**
        - Document retrieval using FAISS
        - Semantic search with embeddings
        - Context-aware answer generation
        """)
        
        st.markdown("---")
        st.metric("Indexed Chunks", num_chunks)
        st.metric("Top-K Results", 5)
        
        st.markdown("---")
        st.header("Sample Questions")
        sample_questions = [
            "What was the revenue?",
            "What is the profit margin?",
            "Tell me about EBITDA",
            "How was the performance?",
            "What is the free cash flow?"
        ]
        
        for q in sample_questions:
            if st.button(q, key=q):
                st.session_state.query = q
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Ask a Question")
        
        # Query input
        query = st.text_input(
            "Enter your financial query:",
            value=st.session_state.get('query', ''),
            placeholder="e.g., What was the revenue of Reliance Industries?",
            key="query_input"
        )
        
        if st.button("🔍 Search", type="primary"):
            if query.strip():
                with st.spinner("Searching financial statements..."):
                    # Get response
                    response = rag_engine.query(query)
                    
                    # Display answer
                    st.markdown("### Answer")
                    st.info(response['answer'])
                    
                    # Display retrieved sources
                    if response['retrieved_chunks']:
                        st.markdown("### Retrieved Sources")
                        
                        for i, chunk in enumerate(response['retrieved_chunks'][:3], 1):
                            with st.expander(
                                f"Source {i}: {chunk['company']} ({chunk['year']}) "
                                f"- Similarity: {chunk['similarity_score']:.2f}"
                            ):
                                st.markdown(f"**Company:** {chunk['company']}")
                                st.markdown(f"**Year:** {chunk['year']}")
                                st.markdown(f"**Text:**")
                                st.text_area(
                                    "Context",
                                    chunk['text'],
                                    height=150,
                                    key=f"chunk_{i}",
                                    label_visibility="collapsed"
                                )
            else:
                st.warning("Please enter a question.")
    
    with col2:
        st.header("Statistics")
        
        if 'query_input' in st.session_state and st.session_state.query_input:
            response = rag_engine.query(st.session_state.query_input)
            
            st.metric("Sources Found", response['num_sources'])
            
            if response['retrieved_chunks']:
                avg_similarity = np.mean([
                    c['similarity_score'] for c in response['retrieved_chunks']
                ])
                st.metric("Avg. Similarity", f"{avg_similarity:.2f}")
                
                companies = set(c['company'] for c in response['retrieved_chunks'])
                st.metric("Companies", len(companies))
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        <small>RAG-Powered Financial Statement Analyzer | Built with Streamlit & FAISS</small>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
