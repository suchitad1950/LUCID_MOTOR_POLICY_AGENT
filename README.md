# 🚗 Lucid Motors Policy Assistant

A beginner-friendly AI assistant with **two different implementations** for answering questions about Lucid Motors policies.

## 🎯 Two Versions Available

### 1. **Simple Version** (`simple_policy_assistant.py`)
- Basic multi-agent system
- Easy to understand for beginners
- Direct question routing
- Command-line interface

### 2. **Advanced LangGraph Version** (`langgraph_policy_assistant.py`) ⭐️ NEW
- Advanced multi-agent system using LangGraph
- Visual workflow with 4 processing steps
- State management between agents
- Enhanced routing and confidence scoring
- Memory and conversation tracking

## 🚀 Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Add Your OpenAI API Key
Create a `.env` file:
```
OPENAI_API_KEY=your_openai_api_key_here
```

### Run the Assistant

**Simple Version:**
```bash
python3 simple_policy_assistant.py
```

**LangGraph Version (Recommended):**
```bash
python3 langgraph_policy_assistant.py
```

## 🤖 How the LangGraph System Works

The LangGraph version processes questions through a 4-step workflow:

1. **🔍 Analyze Question** - AI analyzes the question topic and intent
2. **🧭 Route to Agent** - Selects the best specialist agent with confidence scoring
3. **💭 Generate Answer** - Selected agent searches knowledge and creates answer
4. **🎁 Finalize Response** - Formats result with metadata and sources

## 📋 Available Agents

- **🔒 Privacy Agent** - Candidate privacy and data collection policies
- **🔋 Charging Agent** - Charging services, fees, and equipment policies  
- **📶 Connectivity Agent** - Connected vehicle services and digital features
- **🛡️ Warranty Agent** - Vehicle warranty coverage and claims

## 💡 Sample Questions

**Privacy**: "What personal information does Lucid Motors collect?"  
**Charging**: "What are the charging fees?"  
**Connectivity**: "What connectivity services are available?"  
**Warranty**: "What does the warranty cover?"

## 🛠️ Technical Features

### LangGraph Advantages
- **State Management** - Tracks information flow between processing steps
- **Memory** - Remembers conversation context
- **Workflow Visualization** - Clear step-by-step processing
- **Error Handling** - Robust error recovery at each step
- **Confidence Scoring** - Shows how confident the routing decision is

### Simple Version Benefits
- **Beginner Friendly** - Easier to understand code structure
- **Lightweight** - Fewer dependencies
- **Direct Processing** - Straightforward question → answer flow

## 📁 Files Structure

```
├── simple_policy_assistant.py      # Simple version
├── langgraph_policy_assistant.py   # LangGraph version  
├── requirements.txt                # Python dependencies
├── README.md                       # This documentation
├── .env                           # Your API key (you create this)
└── *.pdf                         # Policy documents (4 files)
```

## 🎉 Features Comparison

| Feature | Simple Version | LangGraph Version |
|---------|---------------|-------------------|
| Multi-Agent Routing | ✅ | ✅ |
| PDF Processing | ✅ | ✅ |
| Question Analysis | Basic | Advanced |
| Confidence Scoring | No | ✅ |
| State Management | No | ✅ |
| Memory | No | ✅ |
| Workflow Steps | 1 | 4 |
| Error Recovery | Basic | Advanced |
| Beginner Friendly | ⭐️⭐️⭐️ | ⭐️⭐️ |
| Advanced Features | ⭐️ | ⭐️⭐️⭐️ |

## 🚀 Get Started

Try both versions and see which one you prefer! The LangGraph version provides more detailed insights into how your questions are processed, while the simple version is great for learning the basics.

**Start with:** `python3 langgraph_policy_assistant.py`