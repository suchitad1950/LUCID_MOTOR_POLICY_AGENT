"""
LUCID MOTORS LANGGRAPH MULTI-AGENT SYSTEM
==========================================
A beginner-friendly multi-agent system using LangGraph for Lucid Motors policies.

Features:
- 4 specialized AI agents with LangGraph workflow
- Visual workflow execution
- State management between agents
- Beginner-friendly with detailed comments
- Enhanced routing and decision making

Usage: python langgraph_policy_assistant.py
"""

import os
from typing import Dict, List, Any, TypedDict, Annotated
from dotenv import load_dotenv

# LangGraph imports
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

# LangChain imports
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# PDF processing
from PyPDF2 import PdfReader

load_dotenv()

# Define the state that flows through our LangGraph
class AgentState(TypedDict):
    """State that flows through the multi-agent workflow"""
    question: str                    # Original user question
    analysis: str                   # Question analysis results
    selected_agent: str            # Which agent was selected
    agent_confidence: float        # Confidence in agent selection
    answer: str                    # Final answer
    sources: List[Dict]           # Source documents
    conversation_history: List   # Previous messages
    metadata: Dict[str, Any]     # Additional information

class PolicyAgent:
    """Individual policy agent with specialized knowledge"""
    
    def __init__(self, name: str, policy_type: str, description: str, pdf_file: str):
        self.name = name
        self.policy_type = policy_type
        self.description = description
        self.pdf_file = pdf_file
        self.vectorstore = None
        self.llm = ChatOpenAI(temperature=0.1, model="gpt-3.5-turbo")
        
        # Load and process the PDF for this agent
        self._load_knowledge()
    
    def _load_knowledge(self):
        """Load and process PDF knowledge for this agent"""
        print(f"📚 Loading knowledge for {self.name}...")
        
        try:
            # Read PDF
            text = self._extract_pdf_text(self.pdf_file)
            if not text:
                print(f"❌ No text extracted from {self.pdf_file}")
                return
            
            # Create chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_text(text)
            
            # Create documents
            documents = [
                Document(
                    page_content=chunk,
                    metadata={"source": self.pdf_file, "agent": self.name, "chunk": i}
                )
                for i, chunk in enumerate(chunks)
            ]
            
            # Create vectorstore
            embeddings = OpenAIEmbeddings()
            self.vectorstore = FAISS.from_documents(documents, embeddings)
            
            print(f"✅ {self.name} loaded with {len(chunks)} knowledge chunks")
            
        except Exception as e:
            print(f"❌ Error loading knowledge for {self.name}: {e}")
    
    def _extract_pdf_text(self, pdf_file: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(pdf_file, 'rb') as file:
                reader = PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text.strip():
                        text += page_text + "\n"
            return text
        except Exception as e:
            print(f"❌ Error reading PDF {pdf_file}: {e}")
            return ""
    
    def search_knowledge(self, question: str, k: int = 3) -> List[Document]:
        """Search this agent's knowledge base"""
        if not self.vectorstore:
            return []
        
        try:
            return self.vectorstore.similarity_search(question, k=k)
        except Exception as e:
            print(f"❌ Error searching knowledge for {self.name}: {e}")
            return []
    
    def answer_question(self, question: str, context_docs: List[Document]) -> str:
        """Generate answer using this agent's knowledge"""
        if not context_docs:
            return f"I couldn't find relevant information in the {self.policy_type} documents."
        
        # Combine context
        context = "\n\n".join([doc.page_content for doc in context_docs])
        
        # Create specialized prompt
        prompt = ChatPromptTemplate.from_template("""
        You are a specialized assistant for {policy_type} at Lucid Motors.
        
        Your role: {description}
        
        Context from {policy_type}:
        {context}
        
        Question: {question}
        
        Instructions:
        1. Answer based ONLY on the provided context
        2. Be specific and reference policy sections when possible
        3. Use clear, professional language
        4. If information is incomplete, say so
        5. Focus on {policy_type} - don't speculate about other policies
        
        Answer:
        """)
        
        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "policy_type": self.policy_type,
                "description": self.description,
                "context": context,
                "question": question
            })
            return response.content
            
        except Exception as e:
            return f"Error generating answer: {e}"

class LangGraphPolicySystem:
    """Main LangGraph multi-agent system"""
    
    def __init__(self):
        self.agents = {}
        self.graph = None
        self.memory = MemorySaver()
        
        # Initialize agents
        self._setup_agents()
        
        # Build LangGraph workflow
        self._build_graph()
    
    def _setup_agents(self):
        """Create all specialized policy agents"""
        print("🚀 Setting up LangGraph Multi-Agent System...")
        
        agent_configs = [
            {
                "name": "privacy_agent",
                "policy_type": "Candidate Privacy Policy",
                "description": "Expert in candidate privacy, data collection, hiring process privacy, and data protection rights",
                "pdf": "LUCID MOTOR candidate-privacy-notice.pdf"
            },
            {
                "name": "charging_agent",
                "policy_type": "Charging Terms and Conditions",
                "description": "Expert in charging services, payment terms, charging station usage, and charging equipment policies",
                "pdf": "lucidmotor-charging-terms-and-conditions-01032025.pdf"
            },
            {
                "name": "connectivity_agent",
                "policy_type": "Connectivity Services Terms",
                "description": "Expert in connectivity services, digital features, software terms, and connected vehicle services",
                "pdf": "lucidmotor-connectivity-services-terms-and-conditions-100324.pdf"
            },
            {
                "name": "warranty_agent",
                "policy_type": "Vehicle Warranty Policy",
                "description": "Expert in vehicle warranty coverage, warranty terms, claims process, and warranty limitations",
                "pdf": "LUCIDMOTORWARR_New-Vehicle-Limited-Warranty_enUS_2025.40.5.pdf"
            }
        ]
        
        for config in agent_configs:
            if os.path.exists(config["pdf"]):
                agent = PolicyAgent(
                    name=config["name"],
                    policy_type=config["policy_type"],
                    description=config["description"],
                    pdf_file=config["pdf"]
                )
                if agent.vectorstore:  # Only add if knowledge was loaded successfully
                    self.agents[config["name"]] = agent
            else:
                print(f"⚠️ PDF not found: {config['pdf']}")
        
        print(f"✅ Created {len(self.agents)} specialized agents")
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        print("🔧 Building LangGraph workflow...")
        
        # Create the workflow graph
        workflow = StateGraph(AgentState)
        
        # Add nodes (workflow steps)
        workflow.add_node("analyze_question", self._analyze_question)
        workflow.add_node("route_to_agent", self._route_to_agent)
        workflow.add_node("generate_answer", self._generate_answer)
        workflow.add_node("finalize_response", self._finalize_response)
        
        # Define the workflow edges (how nodes connect)
        workflow.set_entry_point("analyze_question")
        workflow.add_edge("analyze_question", "route_to_agent")
        workflow.add_edge("route_to_agent", "generate_answer")
        workflow.add_edge("generate_answer", "finalize_response")
        workflow.add_edge("finalize_response", END)
        
        # Compile the graph
        self.graph = workflow.compile(checkpointer=self.memory)
        print("✅ LangGraph workflow built successfully")
    
    def _analyze_question(self, state: AgentState) -> AgentState:
        """Step 1: Analyze the user's question"""
        print(f"🔍 Analyzing question: '{state['question']}'")
        
        analyzer_llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
        
        analysis_prompt = ChatPromptTemplate.from_template("""
        Analyze this question about Lucid Motors policies:
        
        Question: {question}
        
        Provide analysis in this format:
        - Topic: [main topic]
        - Keywords: [key terms]
        - Intent: [what user wants to know]
        - Complexity: [simple/moderate/complex]
        
        Analysis:
        """)
        
        try:
            chain = analysis_prompt | analyzer_llm
            analysis = chain.invoke({"question": state["question"]})
            state["analysis"] = analysis.content
            print(f"📋 Question analysis completed")
        except Exception as e:
            state["analysis"] = f"Analysis error: {e}"
            print(f"❌ Analysis error: {e}")
        
        return state
    
    def _route_to_agent(self, state: AgentState) -> AgentState:
        """Step 2: Route question to the best agent"""
        print(f"🧭 Routing question to best agent...")
        
        router_llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
        
        # Get agent descriptions
        agent_info = []
        for name, agent in self.agents.items():
            agent_info.append(f"- {name}: {agent.description}")
        
        routing_prompt = ChatPromptTemplate.from_template("""
        Route this question to the most appropriate Lucid Motors policy agent:
        
        Question: {question}
        Analysis: {analysis}
        
        Available agents:
        {agent_info}
        
        Instructions:
        1. Choose the BEST agent for this specific question
        2. Provide a confidence score (0.0-1.0)
        3. Explain your reasoning
        
        Respond in this format:
        Agent: [agent_name]
        Confidence: [0.0-1.0]
        Reasoning: [why this agent]
        """)
        
        try:
            chain = routing_prompt | router_llm
            routing = chain.invoke({
                "question": state["question"],
                "analysis": state.get("analysis", ""),
                "agent_info": "\n".join(agent_info)
            })
            
            # Parse routing decision
            routing_text = routing.content
            lines = routing_text.split('\n')
            
            for line in lines:
                if line.startswith('Agent:'):
                    agent_name = line.split(':', 1)[1].strip()
                    if agent_name in self.agents:
                        state["selected_agent"] = agent_name
                elif line.startswith('Confidence:'):
                    try:
                        confidence = float(line.split(':', 1)[1].strip())
                        state["agent_confidence"] = confidence
                    except:
                        state["agent_confidence"] = 0.5
            
            # Fallback to first agent if no valid selection
            if "selected_agent" not in state:
                state["selected_agent"] = list(self.agents.keys())[0]
                state["agent_confidence"] = 0.3
            
            print(f"🎯 Selected: {state['selected_agent']} (confidence: {state.get('agent_confidence', 0.5):.2f})")
            
        except Exception as e:
            # Fallback routing
            state["selected_agent"] = list(self.agents.keys())[0]
            state["agent_confidence"] = 0.1
            print(f"❌ Routing error: {e}, defaulting to {state['selected_agent']}")
        
        return state
    
    def _generate_answer(self, state: AgentState) -> AgentState:
        """Step 3: Generate answer using selected agent"""
        agent_name = state["selected_agent"]
        agent = self.agents[agent_name]
        
        print(f"💭 {agent.name.replace('_', ' ').title()} is generating answer...")
        
        try:
            # Search agent's knowledge base
            docs = agent.search_knowledge(state["question"])
            
            # Generate answer
            answer = agent.answer_question(state["question"], docs)
            
            state["answer"] = answer
            state["sources"] = [
                {
                    "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "chunk": doc.metadata.get("chunk", 0)
                }
                for doc in docs
            ]
            
            print(f"✅ Answer generated with {len(docs)} sources")
            
        except Exception as e:
            state["answer"] = f"Error generating answer: {e}"
            state["sources"] = []
            print(f"❌ Answer generation error: {e}")
        
        return state
    
    def _finalize_response(self, state: AgentState) -> AgentState:
        """Step 4: Finalize and format the response"""
        print(f"🎁 Finalizing response...")
        
        # Add metadata
        state["metadata"] = {
            "agent_used": state["selected_agent"],
            "confidence": state.get("agent_confidence", 0.0),
            "sources_count": len(state.get("sources", [])),
            "processing_complete": True
        }
        
        print(f"✅ Response finalized")
        return state
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """Main method to ask a question through the LangGraph workflow"""
        print("\n" + "="*60)
        print(f"🤖 LangGraph Multi-Agent Processing")
        print("="*60)
        
        # Initial state
        initial_state = {
            "question": question,
            "analysis": "",
            "selected_agent": "",
            "agent_confidence": 0.0,
            "answer": "",
            "sources": [],
            "conversation_history": [],
            "metadata": {}
        }
        
        try:
            # Run the workflow
            final_state = self.graph.invoke(
                initial_state,
                config={"configurable": {"thread_id": "main_conversation"}}
            )
            
            return final_state
            
        except Exception as e:
            print(f"❌ Workflow error: {e}")
            return {
                "question": question,
                "answer": f"Error processing question: {e}",
                "sources": [],
                "metadata": {"error": True}
            }

def display_result(result: Dict[str, Any]):
    """Display the result in a user-friendly format"""
    print("\n" + "="*60)
    print("📝 RESULT")
    print("="*60)
    
    print(f"\n❓ Question: {result['question']}")
    print(f"\n🤖 Agent Used: {result['metadata'].get('agent_used', 'Unknown').replace('_', ' ').title()}")
    print(f"📊 Confidence: {result['metadata'].get('confidence', 0.0)*100:.1f}%")
    
    print(f"\n💡 Answer:")
    print("-" * 40)
    print(result['answer'])
    
    if result.get('sources'):
        print(f"\n📚 Sources ({len(result['sources'])} sections):")
        for i, source in enumerate(result['sources'], 1):
            print(f"\n{i}. From: {source['source']}")
            print(f"   Content: {source['content']}")

def show_help():
    """Show help information"""
    print("\n💡 SAMPLE QUESTIONS BY CATEGORY:")
    print("="*50)
    
    categories = {
        "🔒 Privacy Questions": [
            "What personal information does Lucid Motors collect from job candidates?",
            "How long is candidate data retained?",
            "What are my privacy rights during the hiring process?"
        ],
        "🔋 Charging Questions": [
            "What are the charging fees for Lucid vehicles?",
            "How do I pay for charging services?",
            "What happens if charging equipment is damaged?"
        ],
        "📶 Connectivity Questions": [
            "What connectivity services does Lucid Motors provide?",
            "How is my connected vehicle data protected?",
            "What happens if connectivity services are discontinued?"
        ],
        "🛡️ Warranty Questions": [
            "What does the Lucid vehicle warranty cover?",
            "How long does the battery warranty last?",
            "What voids the vehicle warranty?"
        ]
    }
    
    for category, questions in categories.items():
        print(f"\n{category}:")
        for i, question in enumerate(questions, 1):
            print(f"  {i}. {question}")

def main():
    """Main application"""
    print("🚗 LUCID MOTORS LANGGRAPH MULTI-AGENT SYSTEM")
    print("="*60)
    
    # Check requirements
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Please set OPENAI_API_KEY in your .env file")
        return
    
    try:
        # Initialize the LangGraph system
        system = LangGraphPolicySystem()
        
        if not system.agents:
            print("❌ No agents could be created. Check your PDF files.")
            return
        
        print(f"\n🎉 LangGraph system ready with {len(system.agents)} agents!")
        print("\n" + "="*60)
        print("💬 INTERACTIVE MODE")
        print("Commands: 'help' for examples, 'quit' to exit")
        print("="*60)
        
        while True:
            try:
                question = input("\n❓ Your question: ").strip()
                
                if not question:
                    continue
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thank you for using the LangGraph Policy Assistant!")
                    break
                
                if question.lower() == 'help':
                    show_help()
                    continue
                
                # Process question through LangGraph workflow
                result = system.ask_question(question)
                display_result(result)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ System initialization error: {e}")

if __name__ == "__main__":
    main()