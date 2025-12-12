# 🚗 Simple Lucid Motors Policy Assistant

A beginner-friendly AI assistant that answers questions about Lucid Motors policies using 4 specialized agents.

## What it does

- **Privacy Agent**: Answers questions about candidate privacy and data collection
- **Charging Agent**: Answers questions about charging services and fees  
- **Connectivity Agent**: Answers questions about connected car features
- **Warranty Agent**: Answers questions about vehicle warranty coverage

## Quick Start (3 steps)

### 1. Install Python packages
```bash
pip install -r requirements.txt
```

### 2. Add your OpenAI API key
Create a file called `.env` and add:
```
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Run the assistant
```bash
python simple_policy_assistant.py
```

## What you need

- ✅ Python 3.7 or newer
- ✅ OpenAI API key (get one at platform.openai.com)
- ✅ Your 4 PDF policy documents (already included)

## Sample Questions

**Privacy**: "What personal information does Lucid Motors collect?"
**Charging**: "What are the charging fees?"
**Connectivity**: "What connectivity services are available?"
**Warranty**: "What does the warranty cover?"

## Files in this folder

- `simple_policy_assistant.py` - The main program (run this!)
- `requirements.txt` - List of Python packages needed
- `.env` - Your OpenAI API key (you create this)
- `*.pdf` - The 4 Lucid Motors policy documents

## How it works

1. Reads your PDF policy documents
2. Creates specialized AI agents for each policy type
3. Routes your questions to the right agent
4. Gives you answers with source references

That's it! Simple and powerful. 🎉