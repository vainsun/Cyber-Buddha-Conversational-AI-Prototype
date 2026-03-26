import sys
import logging
from pathlib import Path

# Add the project root to Python path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from cyber_buddha_chatbot import CyberBuddhaChatbot
    from config import Config
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please ensure all dependencies are installed: pip install -r requirements.txt")
    sys.exit(1)

# Configure logging for the main script
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main execution function with comprehensive error handling"""
    try:
        print("=" * 60)
        print(" Welcome to Cyber Buddha Chatbot ")
        print("=" * 60)
        print("Type 'bye', 'goodbye', 'exit', or 'quit' to end the conversation")
        print("-" * 60)
        
        # Initialize chatbot
        logger.info("Initializing Cyber Buddha Chatbot...")
        chatbot = CyberBuddhaChatbot()
        
        # Check if chatbot is healthy
        if not chatbot.is_healthy():
            logger.warning("Chatbot initialization completed with warnings")
            print("Some features may not be available, but the chatbot will still work!")
        else:
            logger.info("Chatbot initialized successfully")
            print("Chatbot ready!")
        
        print()
        
        # Display greeting
        chatbot.greeting()
        print()
        
        # Main conversation loop
        conversation_count = 0
        while chatbot.conversation_is_active:
            try:
                # Get user input
                user_input = chatbot.receive_input()
                
                # Handle empty input
                if not user_input.strip():
                    print("Please enter a message or type 'bye' to exit.")
                    continue
                
                # Process input and generate response
                processed_input = chatbot.process_input(user_input)
                response = chatbot.generate_response(processed_input)
                
                # Display response
                if chatbot.conversation_is_active:  # Only display if conversation continues
                    print(f"🧘 {chatbot.name}: {response}")
                    print()
                
                conversation_count += 1
                
            except KeyboardInterrupt:
                print("\n\n Goodbye! May you find peace and happiness.")
                logger.info("Conversation interrupted by user")
                break
                
            except EOFError:
                print("\n\n Input stream ended. Goodbye!")
                logger.info("Input stream ended")
                break
                
            except Exception as e:
                logger.error(f"Error during conversation: {e}")
                print(f"An error occurred: {e}")
                print("Let's try again...")
                continue
        
        # Final statistics
        if conversation_count > 0:
            print(f"Thank you for chatting! We exchanged {conversation_count} message(s).")
        
        logger.info(f"Conversation ended after {conversation_count} exchanges")
        
    except KeyboardInterrupt:
        print("\n\n Goodbye! May you find peace and happiness.")
        logger.info("Application interrupted by user")
        
    except Exception as e:
        logger.error(f"Critical error: {e}")
        print(f"A critical error occurred: {e}")
        print("Please check your configuration and try again.")
        sys.exit(1)


def check_environment():
    """Check if the environment is properly set up"""
    issues = []
    
    # Check if quotes file exists
    if not Config.QUOTES_FILE.exists():
        issues.append(f"Quotes file not found: {Config.QUOTES_FILE}")
    
    # Check Python version
    if sys.version_info < (3, 8):
        issues.append(f"Python 3.8+ required, found {sys.version}")
    
    # Try importing required packages
    required_packages = ['transformers', 'torch', 'pandas']
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            issues.append(f"Required package not found: {package}")
    
    return issues


def print_help():
    """Print help information"""
    help_text = """
Cyber Buddha Chatbot - Usage Information

COMMANDS:
  python run_cyber_buddha.py        Run the chatbot
  python run_cyber_buddha.py --help Show this help message
  python run_cyber_buddha.py --check Check environment setup

CONVERSATION COMMANDS:
  bye, goodbye, exit, quit    End the conversation
  thank you                   Express gratitude and optionally end
  
TIPS:
  - Ask about Buddhist philosophy and wisdom
  - Share your feelings or concerns for compassionate guidance
  - Type naturally - the chatbot understands casual conversation
  - Be patient - AI responses may take a few seconds

TROUBLESHOOTING:
  - If quotes aren't loading: Check data/buddha_quotes.csv exists
  - If model fails: Check internet connection for initial download
  - For other issues: Check the logs for detailed error messages
"""
    print(help_text)


if __name__ == "__main__":
    # Handle command line arguments
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        
        if arg in ['--help', '-h', 'help']:
            print_help()
            sys.exit(0)
            
        elif arg in ['--check', '-c', 'check']:
            print(" Checking environment setup...")
            issues = check_environment()
            
            if not issues:
                print("Environment setup looks good!")
                sys.exit(0)
            else:
                print("Environment issues found:")
                for issue in issues:
                    print(f"  - {issue}")
                print("\nPlease resolve these issues before running the chatbot.")
                sys.exit(1)
                
        else:
            print(f"Unknown argument: {arg}")
            print("Use --help for usage information")
            sys.exit(1)
    
    # Run the main application
    main()
