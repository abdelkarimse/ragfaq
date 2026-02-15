"""
FAQ RAG Service - Handles banking FAQ retrieval using embeddings
This service loads BankFAQs.csv and retrieves exact answers without generating free text.
Uses NVIDIA embeddings via OpenAI client API, with fallback to mock embeddings for testing.
"""

import os
import csv
import shutil
import numpy as np
import hashlib
from typing import Tuple, List, Dict
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from ..core.config import settings
from ..utils.logger import logger

# Paths
FAQ_CSV_PATH = "./app/services/data/BankFAQs.csv"
CHROMA_DB_PATH = "./app/chroma_db_faq"


class MockEmbeddings(Embeddings):
    """Mock embeddings for testing - generates deterministic embeddings without API calls"""
    
    def __init__(self):
        """Initialize mock embeddings (no API needed)"""
        self.dimension = 384  # Match NVIDIA embedding dimension
        logger.info("✓ Using MOCK embeddings for testing (no API key needed)")
    
    def _text_to_embedding(self, text: str) -> List[float]:
        """Convert text to deterministic embedding using hash"""
        # Create deterministic embedding from text hash
        hash_obj = hashlib.sha256(text.encode())
        hash_bytes = hash_obj.digest()
        
        # Convert hash bytes to embedding vector
        embedding = []
        for i in range(self.dimension):
            byte_val = hash_bytes[i % len(hash_bytes)]
            # Normalize to [-1, 1]
            embedding.append((byte_val / 128.0) - 1.0)
        
        # Normalize to unit vector for similarity
        norm = np.sqrt(sum(x**2 for x in embedding))
        if norm > 0:
            embedding = [x / norm for x in embedding]
        
        return embedding
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        return [self._text_to_embedding(text) for text in texts]
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self._text_to_embedding(text)


class NVIDIAEmbeddings(Embeddings):
    """Custom embedding class for NVIDIA embeddings via OpenAI client"""
    
    def __init__(self, api_key: str, model: str = "nvidia/llama-3.2-nemoretriever-300m-embed-v2"):
        """Initialize NVIDIA embeddings client"""
        self.api_key = api_key
        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://integrate.api.nvidia.com/v1"
        )
        logger.info(f"Initialized NVIDIA embeddings with model: {model}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        embeddings = []
        for text in texts:
            try:
                response = self.client.embeddings.create(
                    input=[text],
                    model=self.model,
                    encoding_format="float",
                    extra_body={"input_type": "passage", "truncate": "NONE"}
                )
                embeddings.append(response.data[0].embedding)
            except Exception as e:
                logger.error(f"Error embedding document: {str(e)}")
                raise
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        try:
            response = self.client.embeddings.create(
                input=[text],
                model=self.model,
                encoding_format="float",
                extra_body={"input_type": "query", "truncate": "NONE"}
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error embedding query: {str(e)}")
            raise


class FAQRAGService:
    """Service for managing FAQ retrieval using RAG with Chroma vector database"""
    
    def __init__(self):
        self.vector_store = None
        self.faq_data = {}  # Store original FAQ data
        self.embeddings = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the FAQ RAG service by loading data and setting up vector store"""
        try:
            logger.info("Initializing FAQ RAG service...")
            
            # Load FAQ data from CSV
            self.faq_data = self._load_faq_csv()
            logger.info(f"Loaded {len(self.faq_data)} FAQs from CSV")
            
            # Check if mock embeddings are explicitly requested
            if settings.use_mock_embeddings:
                logger.info("✓ Using MOCK embeddings (USE_MOCK_EMBEDDINGS=true)")
                self.embeddings = MockEmbeddings()
            elif settings.nvidia_api_key and len(settings.nvidia_api_key) > 50:
                # Try NVIDIA API
                try:
                    self.embeddings = NVIDIAEmbeddings(
                        api_key=settings.nvidia_api_key,
                        model=settings.nvidia_embedding_model
                    )
                    logger.info(f"✓ Using NVIDIA embeddings: {settings.nvidia_embedding_model}")
                except Exception as e:
                    logger.warning(f"NVIDIA API failed ({str(e)[:60]}...). Falling back to mock.")
                    self.embeddings = MockEmbeddings()
            else:
                logger.info("No valid NVIDIA API key. Using mock embeddings for testing.")
                self.embeddings = MockEmbeddings()
            
            # Setup or reload vector store
            self._setup_vector_store()
            logger.info("FAQ RAG service initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing FAQ RAG service: {str(e)}")
            raise
    
    def _load_faq_csv(self) -> Dict[str, Dict]:
        """Load FAQ data from CSV file"""
        faq_dict = {}
        
        if not os.path.exists(FAQ_CSV_PATH):
            logger.warning(f"FAQ CSV file not found at {FAQ_CSV_PATH}")
            return faq_dict
        
        try:
            with open(FAQ_CSV_PATH, 'r', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for idx, row in enumerate(reader):
                    question = row.get('Question', '').strip()
                    answer = row.get('Answer', '').strip()
                    faq_class = row.get('Class', 'general').strip()
                    
                    if question and answer:
                        # Create unique key for FAQ
                        faq_key = f"faq_{idx}"
                        faq_dict[faq_key] = {
                            'question': question,
                            'answer': answer,
                            'class': faq_class
                        }
            
            logger.info(f"Successfully loaded {len(faq_dict)} FAQ entries from CSV")
            return faq_dict
            
        except Exception as e:
            logger.error(f"Error loading FAQ CSV: {str(e)}")
            return {}
    
    def _setup_vector_store(self):
        """Setup or reload the Chroma vector store with FAQ data"""
        try:
            # Remove existing database if it exists
            if os.path.exists(CHROMA_DB_PATH):
                shutil.rmtree(CHROMA_DB_PATH)
                logger.info("Removed existing vector store")
            
            # Create documents from FAQ data
            documents = []
            for faq_key, faq_content in self.faq_data.items():
                # Create document with question as main content and answer as metadata
                doc = Document(
                    page_content=faq_content['question'],
                    metadata={
                        'answer': faq_content['answer'],
                        'class': faq_content['class'],
                        'faq_id': faq_key
                    }
                )
                documents.append(doc)
            
            # Create vector store
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=CHROMA_DB_PATH
            )
            
            logger.info(f"Vector store created with {len(documents)} FAQ documents")
            
        except Exception as e:
            logger.error(f"Error setting up vector store: {str(e)}")
            raise
    
    def query(self, user_question: str, k: int = 3) -> Dict:
        """
        Query the FAQ vector store for relevant FAQs
        
        Args:
            user_question: The user's question
            k: Number of top results to retrieve
        
        Returns:
            Dictionary with best matching FAQ and confidence score
        """
        try:
            if not self.vector_store:
                logger.error("Vector store not initialized")
                return {
                    'success': False,
                    'message': 'FAQ service not ready',
                    'answer': None,
                    'source_question': None,
                    'confidence': 0.0
                }
            
            # Perform similarity search
            results = self.vector_store.similarity_search_with_score(
                user_question, 
                k=k
            )
            
            if not results:
                logger.warning(f"No results found for query: {user_question}")
                return {
                    'success': False,
                    'message': 'No matching FAQ found',
                    'answer': None,
                    'source_question': None,
                    'confidence': 0.0
                }
            
            # Get the best match (lowest score is best in Chroma)
            best_doc, score = results[0]
            
            # Calculate confidence (convert distance to similarity)
            # Lower distance = higher similarity
            confidence = max(0, 1 - score)
            
            # Extract answer from metadata
            answer = best_doc.metadata.get('answer', '')
            source_question = best_doc.page_content
            
            logger.info(f"Query matched with confidence: {confidence:.2f}")
            
            return {
                'success': True,
                'message': 'FAQ match found',
                'answer': answer,
                'source_question': source_question,
                'confidence': confidence,
                'class': best_doc.metadata.get('class', 'general')
            }
            
        except Exception as e:
            logger.error(f"Error querying FAQ service: {str(e)}")
            return {
                'success': False,
                'message': f'Error querying FAQs: {str(e)}',
                'answer': None,
                'source_question': None,
                'confidence': 0.0
            }
    
    def get_faq_stats(self) -> Dict:
        """Get statistics about loaded FAQs"""
        classes = {}
        for faq in self.faq_data.values():
            faq_class = faq.get('class', 'general')
            classes[faq_class] = classes.get(faq_class, 0) + 1
        
        return {
            'total_faqs': len(self.faq_data),
            'classes': classes,
            'embedding_model': settings.nvidia_embedding_model,
            'generation_model': settings.nvidia_generation_model
        }


# Global instance
_faq_service = None


def get_faq_service() -> FAQRAGService:
    """Get or create the FAQ RAG service instance"""
    global _faq_service
    if _faq_service is None:
        _faq_service = FAQRAGService()
    return _faq_service


def reload_faq_service():
    """Reload the FAQ service (useful for hot-reloading FAQs)"""
    global _faq_service
    _faq_service = FAQRAGService()
    return _faq_service
