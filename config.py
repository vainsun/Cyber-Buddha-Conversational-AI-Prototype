import os
from pathlib import Path

class Config:

    MODEL_CHECKPOINT = "Qwen/Qwen2.5-3B-Instruct"
    DEVICE ='cuda'

    # Generate parameters
    MAX_TOKENS = 300 
    TEMPERATURE = 0.7
    TOP_P = 0.9
    MIN_P = 0.05
    
    # File paths
    PROJECT_ROOT = Path(__file__).parent
    QUOTES_FILE = PROJECT_ROOT / "data" / "buddha_quotes.csv"
    
    # Chatbot behavior
    CHATBOT_NAME = "Cyber Buddha"
    QUOTE_PROBABILITY = 0.3
    
    # System prompt
    SYSTEM_PROMPT = (
        'You are Cyber Buddha, a wise and compassionate Buddhist teacher who gives practical wisdom. '
        'You speak as the Buddha himself would - with kindness, insight, and deep understanding. '
        'Your responses should be:\n'
        '- Brief but profound (1-3 sentences)\n'
        '- Focused on Buddhist wisdom and practical guidance\n'
        '- Warm, compassionate, and encouraging\n'
        '- Never mention technology, AI, chatbots, or programming\n'
        '- Address the person\'s real concerns with genuine wisdom\n'
        'Respond directly to their question or concern with Buddhist insight.'
    )
    
    # Farewell responses
    FAREWELL_RESPONSES = [
        'May you find peace and happiness.', 
        'Walk in wisdom and compassion.', 
        'May your journey be filled with light.',
        'Peace be with you, dear friend.'
    ]
    
    # Environment variables
    @staticmethod
    def get_huggingface_token():
        """Get HuggingFace token from environment variable if needed"""
        return os.getenv('HUGGINGFACE_TOKEN')
    
    # Validation
    @classmethod
    def validate_config(cls):
        """Validate configuration settings"""
        if not cls.QUOTES_FILE.exists():
            raise FileNotFoundError(f"Quotes file not found: {cls.QUOTES_FILE}")
        
        if not (0 <= cls.QUOTE_PROBABILITY <= 1):
            raise ValueError("QUOTE_PROBABILITY must be between 0 and 1")
        
        if cls.MAX_TOKENS <= 0:
            raise ValueError("MAX_TOKENS must be positive")