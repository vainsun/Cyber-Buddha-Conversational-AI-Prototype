# Cyber Buddha Chatbot

A Buddhist-themed AI chatbot that provides wisdom and guidance through compassionate responses. Combines curated Buddha quotes with AI-generated insights using the Qwen2.5-3B-Instruct language model.

## Installation

1. **Clone the repository**

2. **Setting up your conda environment**
Open you the software program terminal (on Mac) or anaconda prompt (on Windows).
In your terminal navigate to this folder and run the following commands, one after the other:
   ```bash
   conda create --name chatbot python=3.10
   conda activate nlp
   pip install -r requirements.txt
   ```

## Usage

**Run the chatbot:**
```bash
python run_cyber_buddha.py
```

## Dependencies

- `transformers>=4.35.0`
- `torch>=2.0.0`
- `pandas>=1.3.0`
- `numpy>=1.21.0`
- `accelerate>=0.20.0`
- `tokenizers>=0.14.0`
- `huggingface-hub>=0.15.0`
- `safetensors>=0.3.0`
- `tqdm>=4.60.0`
- `requests>=2.25.0`

## Configuration

Edit `config.py` to customize:

```python
# Model selection
MODEL_CHECKPOINT = "Qwen/Qwen2.5-3B-Instruct"  # Change model here

# Response behavior
QUOTE_PROBABILITY = 0.3  # Chance of quote vs AI response (0.0-1.0)
MAX_TOKENS = 300  # Maximum response length
TEMPERATURE = 0.7  # Response creativity (0.0-2.0)
```

## File Structure

```
cyber-buddha-chatbot/
├── run_cyber_buddha.py 
├── cyber_buddha_chatbot.py
├── chatbot_base.py
├── config.py
├── requirements.txt
└── data/
    └── buddha_quotes.csv
```

## First Run

**The first time you run the chatbot, it will:**
1. Download the AI model - this may take several minutes
2. Load the model into memory
3. Start the conversation