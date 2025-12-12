"""
ROBUST LUCID MOTORS POLICY ASSISTANT
====================================
A more reliable version that handles timeouts and shows progress
"""

import os
import sys
import signal
from contextlib import contextmanager
from dotenv import load_dotenv

# Load environment
load_dotenv()

def timeout_handler(signum, frame):
    raise TimeoutError("Operation timed out")

@contextmanager
def timeout(seconds):
    """Context manager for timing out operations"""
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

class SimpleAgent:
    """A simplified agent without complex embeddings"""
    
    def __init__(self, name, policy_type, pdf_file):
        self.name = name
        self.policy_type = policy_type
        self.pdf_file = pdf_file
        self.knowledge = ""
        
        print(f"📚 Loading {name}...")
        self._load_pdf()
    
    def _load_pdf(self):
        """Load PDF content as simple text"""
        try:
            from PyPDF2 import PdfReader
            
            with open(self.pdf_file, 'rb') as file:
                reader = PdfReader(file)
                text = ""
                for i, page in enumerate(reader.pages[:10]):  # Limit to first 10 pages for speed
                    page_text = page.extract_text()
                    if page_text.strip():
                        text += page_text + "\n"
                    
                    if i % 3 == 0:  # Show progress
                        print(f"  Processed page {i+1}/{min(10, len(reader.pages))}")
                
                self.knowledge = text[:10000]  # Limit to first 10k characters
                print(f"✅ {self.name} ready with {len(self.knowledge):,} characters")
                
        except Exception as e:
            print(f"❌ Error loading {self.pdf_file}: {e}")
            self.knowledge = f"Error loading {self.policy_type} document."
    
    def is_relevant(self, question):
        """Check if this agent is relevant for the question"""
        question_lower = question.lower()
        
        # Simple keyword matching
        keywords = {
            "privacy_agent": ["privacy", "personal", "data", "information", "candidate", "hiring"],
            "charging_agent": ["charging", "charge", "payment", "fees", "station", "electric"],
            "connectivity_agent": ["connectivity", "connected", "software", "digital", "services", "app"],
            "warranty_agent": ["warranty", "coverage", "repair", "defect", "battery", "vehicle"]
        }
        
        agent_keywords = keywords.get(self.name, [])
        score = sum(1 for keyword in agent_keywords if keyword in question_lower)
        return score / len(agent_keywords) if agent_keywords else 0.1
    
    def answer_question(self, question):
        """Answer question using simple text search"""
        try:
            with timeout(30):  # 30 second timeout for API calls
                from langchain_openai import ChatOpenAI
                
                # Find relevant sections
                question_words = question.lower().split()
                relevant_sections = []
                
                sentences = self.knowledge.split('.')
                for sentence in sentences:
                    if any(word in sentence.lower() for word in question_words):
                        relevant_sections.append(sentence.strip())
                        if len(relevant_sections) >= 3:  # Limit to 3 relevant sections
                            break
                
                context = ". ".join(relevant_sections) if relevant_sections else self.knowledge[:1000]
                
                llm = ChatOpenAI(temperature=0.1, model="gpt-3.5-turbo")
                
                prompt = f"""
                You are a specialist in {self.policy_type} for Lucid Motors.
                
                Context from {self.policy_type}:
                {context}
                
                Question: {question}
                
                Instructions:
                1. Answer based only on the provided context
                2. Be specific and reference policy details
                3. If information is limited, say so
                4. Keep response clear and professional
                
                Answer:
                """
                
                response = llm.invoke(prompt)
                return response.content
                
        except TimeoutError:
            return f"⏰ Request timed out. The {self.policy_type} system is busy. Please try again."
        except Exception as e:
            return f"❌ Error processing question: {e}"

def create_simple_system():
    """Create a simplified multi-agent system"""
    print("🚗 LUCID MOTORS SIMPLE POLICY ASSISTANT")
    print("=" * 50)
    
    # Check requirements
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Please set OPENAI_API_KEY in your .env file")
        return None
    
    print("✅ OpenAI API key found")
    
    # Define agents
    agent_configs = [
        ("privacy_agent", "Candidate Privacy Policy", "LUCID MOTOR candidate-privacy-notice.pdf"),
        ("charging_agent", "Charging Terms and Conditions", "lucidmotor-charging-terms-and-conditions-01032025.pdf"),
        ("connectivity_agent", "Connectivity Services", "lucidmotor-connectivity-services-terms-and-conditions-100324.pdf"),
        ("warranty_agent", "Vehicle Warranty", "LUCIDMOTORWARR_New-Vehicle-Limited-Warranty_enUS_2025.40.5.pdf")
    ]
    
    agents = {}
    
    print("\n🤖 Creating agents...")
    for name, policy_type, pdf_file in agent_configs:
        if os.path.exists(pdf_file):
            try:
                agent = SimpleAgent(name, policy_type, pdf_file)
                agents[name] = agent
            except Exception as e:
                print(f"❌ Failed to create {name}: {e}")
        else:
            print(f"⚠️ PDF not found: {pdf_file}")
    
    if not agents:
        print("❌ No agents could be created")
        return None
    
    print(f"\n🎉 System ready with {len(agents)} agents!")
    return agents

def route_question(question, agents):
    """Route question to best agent"""
    print(f"\n🧭 Routing question: '{question}'")
    
    # Calculate relevance scores
    scores = {}
    for name, agent in agents.items():
        scores[name] = agent.is_relevant(question)
    
    # Find best agent
    best_agent = max(scores.items(), key=lambda x: x[1])
    agent_name = best_agent[0]
    confidence = best_agent[1]
    
    print(f"🎯 Selected: {agent_name.replace('_', ' ').title()} (confidence: {confidence:.2f})")
    
    return agent_name

def main():
    """Main application"""
    try:
        # Create system
        agents = create_simple_system()
        if not agents:
            return
        
        # Interactive mode
        print("\n" + "=" * 50)
        print("💬 ASK QUESTIONS ABOUT LUCID MOTORS POLICIES")
        print("Commands: 'help' for examples, 'quit' to exit")
        print("=" * 50)
        
        while True:
            try:
                question = input("\n❓ Your question: ").strip()
                
                if not question:
                    continue
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thank you for using the Lucid Motors Policy Assistant!")
                    break
                
                if question.lower() == 'help':
                    print("\n💡 Sample Questions:")
                    print("• What personal information does Lucid Motors collect?")
                    print("• What are the charging fees?")
                    print("• What connectivity services are available?")
                    print("• What does the vehicle warranty cover?")
                    continue
                
                # Process question
                agent_name = route_question(question, agents)
                agent = agents[agent_name]
                
                print(f"💭 {agent.name.replace('_', ' ').title()} is thinking...")
                
                answer = agent.answer_question(question)
                
                print(f"\n📝 Answer from {agent.policy_type}:")
                print("-" * 40)
                print(answer)
                
                print(f"\n📚 Source: {agent.pdf_file}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ System error: {e}")

if __name__ == "__main__":
    main()