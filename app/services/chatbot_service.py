"""
Chatbot Service - Handles banking FAQ chatbot interactions
Uses prompt engineering to match user questions to exact FAQ answers without generating free text.
"""

from typing import Dict, Optional
from .faq_rag_service import get_faq_service
from ..utils.logger import logger


class BankingFAQChatbot:
    """Banking FAQ Chatbot - Matches user questions to predefined answers"""
    
    RELEVANCE_THRESHOLD = 0.6  
    
    def __init__(self):
        """Initialize the chatbot with FAQ service"""
        self.faq_service = get_faq_service()
        logger.info("Banking FAQ Chatbot initialized")
    
    def chat(self, user_message: str) -> Dict:
        """
        Process user message and return FAQ-based response
        
        Args:
            user_message: The user's question
        
        Returns:
            Dictionary with response, source info, and confidence
        """
        try:
            if not user_message or not user_message.strip():
                return {
                    'success': False,
                    'message': 'Empty question. Please provide a valid banking question.',
                    'response': 'I did not receive a question. Please ask a banking-related FAQ.',
                    'source_question': None,
                    'confidence': 0.0,
                    'is_confident': False
                }
            
            # Query FAQ service
            faq_result = self.faq_service.query(user_message.strip(), k=3)
            
            if not faq_result['success']:
                return {
                    'success': False,
                    'message': faq_result['message'],
                    'response': 'I could not find a matching FAQ for your question. Please try rephrasing or contact support.',
                    'source_question': None,
                    'confidence': 0.0,
                    'is_confident': False
                }
            
            # Check confidence threshold
            confidence = faq_result.get('confidence', 0.0)
            is_confident = confidence >= self.RELEVANCE_THRESHOLD
            
            response = {
                'success': True,
                'message': faq_result.get('message', 'FAQ found'),
                'response': faq_result['answer'],  # Return exact FAQ answer
                'source_question': faq_result['source_question'],
                'confidence': round(confidence, 3),
                'is_confident': is_confident,
                'category': faq_result.get('class', 'general')
            }
            
            if not is_confident:
                response['warning'] = f'Low confidence match ({confidence:.1%}). Answer may not be accurate.'
            
            return response
            
        except Exception as e:
            logger.error(f"Error in chatbot: {str(e)}")
            return {
                'success': False,
                'message': f'Error processing question: {str(e)}',
                'response': 'An error occurred while processing your question.',
                'source_question': None,
                'confidence': 0.0,
                'is_confident': False
            }
    
    def get_faq_categories(self) -> Dict:
        """Get available FAQ categories"""
        stats = self.faq_service.get_faq_stats()
        return {
            'total_faqs': stats['total_faqs'],
            'categories': stats['classes']
        }
    
    def health_check(self) -> Dict:
        """Check if chatbot is ready to process queries"""
        try:
            stats = self.faq_service.get_faq_stats()
            return {
                'status': 'ready' if stats['total_faqs'] > 0 else 'no_faqs',
                'total_faqs_loaded': stats['total_faqs'],
                'categories': stats['classes'],
                'embedding_model': stats['embedding_model']
            }
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e)
            }


_chatbot = None


def get_chatbot() -> BankingFAQChatbot:
    """Get or create chatbot instance"""
    global _chatbot
    if _chatbot is None:
        _chatbot = BankingFAQChatbot()
    return _chatbot
