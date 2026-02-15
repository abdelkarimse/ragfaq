from fastapi import APIRouter
from pydantic import BaseModel
from ..services.chatbot_service import get_chatbot
from ..services.nvidia_llm_service import get_nvidia_llm
from ..schemas.llm_schema import (
    LLMRequest, LLMResponse,
    ChatbotRequest, ChatbotResponse,
    ChatbotStatsResponse, ChatbotHealthResponse,
    GenerateRequest, GenerateResponse
)
from ..utils.logger import logger

router = APIRouter()


# ============ Generation Routes ============
@router.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """
    Generate text using NVIDIA LLM
    
    Uses OpenAI-compatible API to access NVIDIA's generative models.
    """
    try:
        logger.info(f"Generation request received with {len(request.prompt)} chars")
        llm = get_nvidia_llm()
        text = llm.generate(
            prompt=request.prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        return {
            "success": True,
            "generated_text": text,
            "model": llm.model,
            "error": None
        }
    except Exception as e:
        logger.error(f"Error in generation endpoint: {str(e)}")
        return {
            "success": False,
            "generated_text": None,
            "model": "openai/gpt-oss-120b",
            "error": str(e)
        }


# ============ Chatbot Routes ============
@router.post("/chat", response_model=ChatbotResponse)
async def chat(request: ChatbotRequest):
    """
    Banking FAQ Chatbot endpoint
    
    Matches user questions to predefined FAQ answers using RAG.
    Returns exact answers without generating free text.
    """
    try:
        logger.info(f"Chatbot query received: {request.question[:50]}...")
        chatbot = get_chatbot()
        result = chatbot.chat(request.question)
        return result
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        return {
            "success": False,
            "message": f"Error: {str(e)}",
            "response": "An error occurred while processing your question.",
            "source_question": None,
            "confidence": 0.0,
            "is_confident": False
        }


@router.get("/chat/stats", response_model=ChatbotStatsResponse)
async def get_chatbot_stats():
    """Get chatbot statistics (number of FAQs and categories)"""
    try:
        chatbot = get_chatbot()
        stats = chatbot.get_faq_categories()
        return stats
    except Exception as e:
        logger.error(f"Error getting chatbot stats: {str(e)}")
        return {"total_faqs": 0, "categories": {}}


@router.get("/chat/health", response_model=ChatbotHealthResponse)
async def get_chatbot_health():
    """Check chatbot health and readiness"""
    try:
        chatbot = get_chatbot()
        health = chatbot.health_check()
        health['generation_model'] = "openai/gpt-oss-120b"
        return health
    except Exception as e:
        logger.error(f"Error in health check: {str(e)}")
        return {
            "status": "error",
            "total_faqs_loaded": 0,
            "categories": {},
            "embedding_model": None,
            "generation_model": None
        }
