import os
import warnings
import re
import random
import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chatbot_base import ChatbotBase
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TOKENIZERS_PARALLELISM'] = 'False'


class CyberBuddhaChatbot(ChatbotBase):
    """
    A Buddhist-themed chatbot that provides wisdom and comfort through
    both curated quotes and AI-generated responses.
    """
    
    def __init__(self, name: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize the Cyber Buddha Chatbot
        
        Args:
            name: Chatbot name (defaults to Config.CHATBOT_NAME)
            device: Device to run model on (defaults to Config.DEVICE)
        """
        super().__init__(name or Config.CHATBOT_NAME)
        
        # Auto-detect device if not specified
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
                logger.info("CUDA available, using GPU")
            else:
                self.device = 'cpu'
                logger.info("CUDA not available, using CPU")
        else:
            self.device = device
        
        self.quotes: List[str] = []
        self.model = None
        self.tokenizer = None
        
        # Validate configuration
        try:
            Config.validate_config()
        except (FileNotFoundError, ValueError) as e:
            logger.error(f"Configuration validation failed: {e}")
            raise
        
        # Initialize components
        self._load_quotes()
        self._initialize_model()
        
        logger.info(f"Cyber Buddha Chatbot initialized successfully on {self.device}")
    
    def _load_quotes(self) -> None:
        """Load Buddha quotes from CSV file with error handling"""
        try:
            if not Config.QUOTES_FILE.exists():
                raise FileNotFoundError(f"Quotes file not found: {Config.QUOTES_FILE}")
            
            quotes_df = pd.read_csv(Config.QUOTES_FILE)
            
            if 'Quote' not in quotes_df.columns:
                raise KeyError("'Quote' column not found in quotes file")
            
            self.quotes = quotes_df['Quote'].dropna().tolist()
            
            if not self.quotes:
                raise ValueError("No valid quotes found in the file")
            
            logger.info(f"Loaded {len(self.quotes)} quotes successfully")
            
        except Exception as e:
            logger.error(f"Failed to load quotes: {e}")
            # Fallback quotes if file loading fails
            self.quotes = [
                "The mind is everything. What you think you become.",
                "Peace comes from within. Do not seek it without.",
                "In the end, only three things matter: how much you loved, how gently you lived, and how gracefully you let go of things not meant for you."
            ]
            logger.warning(f"Using fallback quotes due to loading error")
    
    def _initialize_model(self) -> None:
        """Initialize the language model with error handling"""
        try:
            logger.info(f"Loading model: {Config.MODEL_CHECKPOINT}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                Config.MODEL_CHECKPOINT,
                token=Config.get_huggingface_token(),
                trust_remote_code=True 
            )
            
            # Set pad token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with basic configuration (no quantization)
            model_kwargs = {
                'token': Config.get_huggingface_token(),
                'trust_remote_code': True,
                'torch_dtype': torch.float32,
            }
            
            self.model = AutoModelForCausalLM.from_pretrained(
                Config.MODEL_CHECKPOINT,
                **model_kwargs
            ).to(self.device)
            
            # Set model to evaluation mode
            self.model.eval()
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            self.model = None
            self.tokenizer = None
            logger.warning("Chatbot will only use quote responses")
    
    def process_input(self, user_input: str) -> str:
        """
        Process user input with validation
        
        Args:
            user_input: Raw user input
            
        Returns:
            Processed input string
        """
        if not isinstance(user_input, str):
            raise ValueError("Input must be a string")
        
        return user_input.strip()
    
    def greeting(self) -> None:
        """Display a fixed greeting message"""
        greeting_msg = f"Hello, I am {self.name}. Ask me anything about life, wisdom, or Buddhist teachings."
        print(greeting_msg)
        logger.info("Greeting displayed")
    
    def farewell(self) -> str:
        """
        Handle farewell interaction
        
        Returns:
            Farewell message
        """
        self.conversation_is_active = False
        farewell_msg = random.choice(Config.FAREWELL_RESPONSES)
        print(farewell_msg)
        logger.info("Conversation ended")
        return "Conversation has terminated"
    
    def get_random_quote(self) -> str:
        """
        Get a random Buddha quote
        
        Returns:
            Random quote string
        """
        if not self.quotes:
            return "May you find peace and wisdom on your journey."
        
        return random.choice(self.quotes)
    
    def _prepare_instruct_str(self, processed_input: str) -> str:
        """
        Prepare instruction string for the model using chat template
        
        Args:
            processed_input: Processed user input
            
        Returns:
            Formatted instruction string
        """
        try:
            # Use proper chat template for large models
            messages = [
                {"role": "system", "content": Config.SYSTEM_PROMPT},
                {"role": "user", "content": processed_input}
            ]
            
            return self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except Exception as e:
            logger.warning(f"Chat template failed, using simple format: {e}")
            # Fallback to simple format
            return f"System: {Config.SYSTEM_PROMPT}\nUser: {processed_input}\nAssistant:"
    
    def _respond_with_llm(self, processed_input: str) -> str:
        """
        Generate response using the language model
        
        Args:
            processed_input: Processed user input
            
        Returns:
            Generated response
        """
        if not self.model or not self.tokenizer:
            logger.warning("Model not available, using quote response")
            return self.get_random_quote()
        
        try:
            # Prepare and tokenize input
            input_str = self._prepare_instruct_str(processed_input)
            input_tokens = self.tokenizer.encode(
                input_str, 
                return_tensors="pt",
                truncation=True,
                max_length=512 
            ).to(self.device)
            
            input_token_len = input_tokens.shape[-1]
            
            # Create attention mask
            attention_mask = torch.ones_like(input_tokens)
            
            # Generate response
            with torch.no_grad():
                output = self.model.generate(
                    input_tokens,
                    attention_mask=attention_mask,
                    max_new_tokens=Config.MAX_TOKENS,
                    temperature=Config.TEMPERATURE,
                    top_p=Config.TOP_P,
                    min_p=Config.MIN_P,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )
            
            # Decode and clean response
            response = self.tokenizer.decode(output[0][input_token_len:], skip_special_tokens=True)
            
            # Clean response
            response = self._clean_response(response)
            
            return response if response else self.get_random_quote()
            
        except Exception as e:
            logger.error(f"Error generating LLM response: {e}")
            return self.get_random_quote()
    
    def _clean_response(self, response: str) -> str:
        """
        Clean the model response
        
        Args:
            response: Raw response from model
            
        Returns:
            Cleaned response
        """
        # Remove common assistant prefixes and suffixes
        patterns_to_remove = [
            r'^(Assistant|AI|Bot|Chatbot):\s*',
            r'^(Cyber Buddha|CyberBuddha):\s*',
            r'<\|.*?\|>',  # Remove special tokens
            r'\[.*?\]',    # Remove brackets
            r'\*.*?\*',    # Remove markdown emphasis if unwanted
        ]
        
        for pattern in patterns_to_remove:
            response = re.sub(pattern, '', response, flags=re.IGNORECASE)
        
        # Split by newlines and take first meaningful sentence
        lines = response.strip().split('\n')
        meaningful_lines = [line.strip() for line in lines if line.strip() and not line.strip().startswith(('*', '-', '•'))]
        
        if meaningful_lines:
            response = meaningful_lines[0]
        
        # Ensure it ends properly
        if response and not response.endswith(('.', '!', '?')):
            if len(response) > 50:  # If it's a longer response, add period
                response += '.'
        
        return response.strip()
    
    def _get_emotional_response(self, processed_input: str) -> Optional[str]:
        """
        Check for emotional states and provide compassionate responses
        
        Args:
            processed_input: Processed user input
            
        Returns:
            Emotional response if detected, None otherwise
        """
        emotional_patterns = {
            r'\b(sad|depressed|down|blue|upset)\b': [
                "I understand you're feeling sad. Remember, this feeling is temporary like clouds passing through the sky.",
                "Sadness is a natural part of life. May you find peace in knowing that joy will return."
            ],
            r'\b(anxious|worried|stressed|nervous)\b': [
                "When anxiety arises, try to breathe deeply and remember: this moment is all we truly have.",
                "Worry is like carrying tomorrow's load with today's strength. Focus on this present moment."
            ],
            r'\b(angry|mad|furious|irritated)\b': [
                "Anger is like grasping a hot coal. Let it go for your own peace.",
                "When anger arises, pause and breathe. Response, not reaction, brings wisdom."
            ],
            r'\b(lonely|alone|isolated)\b': [
                "Even in solitude, you are connected to all beings through compassion.",
                "Loneliness reminds us of our need for connection. You are not truly alone."
            ]
        }
        
        for pattern, responses in emotional_patterns.items():
            if re.search(pattern, processed_input, re.IGNORECASE):
                return random.choice(responses)
        
        return None
    
    def generate_response(self, processed_input: str) -> str:
        """
        Generate response based on processed input
        
        Args:
            processed_input: Processed user input
            
        Returns:
            Generated response
        """
        # Check for farewell patterns
        bye_patterns = [
            r'^(bye|goodbye|end|exit|quit|再见|退出)$',
            r'^(thank you|thanks)(\s+(bye|goodbye))?$'
        ]

        for pattern in bye_patterns:
            if re.search(pattern, processed_input, re.IGNORECASE):
                return self.farewell()

        # Check for emotional states and respond compassionately
        emotional_response = self._get_emotional_response(processed_input)
        if emotional_response:
            return emotional_response

        # Randomly decide between quote and LLM response
        if random.random() < Config.QUOTE_PROBABILITY:
            logger.debug("Using quote response")
            return self.get_random_quote()
        else:
            logger.debug("Using LLM response")
            return self._respond_with_llm(processed_input)

    def is_healthy(self) -> bool:
        """
        Check if chatbot is functioning properly
        
        Returns:
            True if chatbot is healthy, False otherwise
        """
        return (
            len(self.quotes) > 0 and
            self.conversation_is_active and
            (self.model is not None or len(self.quotes) > 0)
        )