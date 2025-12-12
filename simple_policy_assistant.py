"""
SIMPLE LUCID MOTORS POLICY ASSISTANT
====================================
A beginner-friendly multi-agent system that answers questions about Lucid Motors policies.

How it works:
1. Reads your 4 PDF policy documents
2. Creates 4 specialized AI agents (Privacy, Charging, Connectivity, Warranty)
3. Routes your questions to the right agent
4. Gives you answers with sources

Usage: python simple_policy_assistant.py
"""

import os
from dotenv import load_dotenv

# Load your OpenAI API key from .env file
load_dotenv()

def check_requirements():
    """Check if everything is set up correctly"""
    print("🔍 Checking setup...")
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Missing OpenAI API key!")
        print("   Please add OPENAI_API_KEY=your_key_here to your .env file")
        return False
    print("✅ OpenAI API key found")
    
    # Check PDF files
    required_pdfs = [
        "LUCID MOTOR candidate-privacy-notice.pdf",
        "lucidmotor-charging-terms-and-conditions-01032025.pdf", 
        "lucidmotor-connectivity-services-terms-and-conditions-100324.pdf",
        "LUCIDMOTORWARR_New-Vehicle-Limited-Warranty_enUS_2025.40.5.pdf"
    ]
    
    missing_files = []
    for pdf in required_pdfs:
        if os.path.exists(pdf):
            print(f"✅ Found: {pdf}")
        else:
            print(f"❌ Missing: {pdf}")
            missing_files.append(pdf)
    
    if missing_files:
        print(f"\n❌ Please add these {len(missing_files)} missing PDF files to your folder:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    
    # Check Python packages
    try:
        from PyPDF2 import PdfReader
        from langchain_openai import OpenAIEmbeddings, ChatOpenAI
        from langchain_community.vectorstores import FAISS
        print("✅ All required packages are installed")
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        print("   Run: pip install PyPDF2 langchain langchain-openai faiss-cpu python-dotenv")
        return False
    
    return True

def extract_text_from_pdf(pdf_file):
    """Read text from a PDF file - simple version"""
    print(f"📄 Reading {pdf_file}...")
    
    try:
        from PyPDF2 import PdfReader
        
        text = ""
        reader = PdfReader(pdf_file)
        
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            if page_text.strip():
                text += page_text + "\n"
            
            if page_num % 5 == 0:  # Show progress every 5 pages
                print(f"   Read {page_num}/{len(reader.pages)} pages...")
        
        print(f"✅ Extracted {len(text):,} characters from {len(reader.pages)} pages")
        return text
        
    except Exception as e:
        print(f"❌ Error reading {pdf_file}: {e}")
        return ""

def create_simple_agent(name, policy_type, pdf_file):
    """Create one AI agent for one policy document"""
    print(f"\n🤖 Creating {name} agent...")
    
    # Step 1: Read the PDF
    text = extract_text_from_pdf(pdf_file)
    if not text:
        return None
    
    # Step 2: Split text into chunks
    print(f"   Splitting text into chunks...")
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Each chunk is about 1000 characters
        chunk_overlap=100  # 100 characters overlap between chunks
    )
    chunks = splitter.split_text(text)
    print(f"   Created {len(chunks)} text chunks")
    
    # Step 3: Create documents with metadata
    from langchain_core.documents import Document
    documents = []
    for i, chunk in enumerate(chunks):
        doc = Document(
            page_content=chunk,
            metadata={"source": pdf_file, "chunk": i}
        )
        documents.append(doc)
    
    # Step 4: Create vector database for this agent
    print(f"   Creating AI embeddings...")
    from langchain_openai import OpenAIEmbeddings
    from langchain_community.vectorstores import FAISS
    
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    
    print(f"✅ {name} agent ready with {len(chunks)} knowledge chunks!")
    
    return {
        "name": name,
        "type": policy_type,
        "vectorstore": vectorstore,
        "pdf_file": pdf_file
    }

def setup_agents():
    """Create all 4 specialized agents"""
    print("\n🚀 Setting up specialized agents...")
    
    # Define our 4 agents and their PDF files
    agent_configs = [
        {
            "name": "Privacy Agent",
            "type": "Candidate Privacy Policy", 
            "pdf": "LUCID MOTOR candidate-privacy-notice.pdf"
        },
        {
            "name": "Charging Agent",
            "type": "Charging Terms and Conditions",
            "pdf": "lucidmotor-charging-terms-and-conditions-01032025.pdf"
        },
        {
            "name": "Connectivity Agent", 
            "type": "Connectivity Services Terms",
            "pdf": "lucidmotor-connectivity-services-terms-and-conditions-100324.pdf"
        },
        {
            "name": "Warranty Agent",
            "type": "Vehicle Warranty Policy",
            "pdf": "LUCIDMOTORWARR_New-Vehicle-Limited-Warranty_enUS_2025.40.5.pdf"
        }
    ]
    
    # Create each agent
    agents = {}
    for config in agent_configs:
        agent = create_simple_agent(
            config["name"], 
            config["type"], 
            config["pdf"]
        )
        if agent:
            agents[config["name"]] = agent
    
    return agents

def choose_best_agent(question, agents):
    """Decide which agent should answer the question"""
    print(f"\n🧠 Analyzing question: '{question}'")
    
    from langchain_openai import ChatOpenAI
    
    # Create a simple AI to choose the right agent
    llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
    
    agent_descriptions = []
    for name, agent in agents.items():
        agent_descriptions.append(f"- {name}: {agent['type']}")
    
    prompt = f"""
    Question: {question}
    
    Available agents:
    {chr(10).join(agent_descriptions)}
    
    Which agent should answer this question? Reply with just the agent name.
    """
    
    try:
        response = llm.invoke(prompt).content.strip()
        
        # Find matching agent
        for agent_name in agents.keys():
            if agent_name.lower() in response.lower():
                print(f"🎯 Selected: {agent_name}")
                return agent_name
        
        # Default to first agent if no match
        first_agent = list(agents.keys())[0]
        print(f"🎯 Defaulting to: {first_agent}")
        return first_agent
        
    except Exception as e:
        print(f"⚠️ Error choosing agent: {e}")
        return list(agents.keys())[0]

def get_answer(question, agent):
    """Get an answer from a specific agent"""
    print(f"💭 {agent['name']} is thinking...")
    
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
        
        # Find relevant information in the agent's knowledge
        docs = agent["vectorstore"].similarity_search(question, k=3)
        
        if not docs:
            return "I couldn't find relevant information in the policy documents."
        
        # Combine the relevant text
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create a prompt template
        prompt = ChatPromptTemplate.from_template("""
        Answer the question based on the following context from Lucid Motors policy documents:

        Context: {context}

        Question: {question}

        Answer:
        """)
        
        # Create the AI and get answer
        llm = ChatOpenAI(temperature=0.1, model="gpt-3.5-turbo")
        chain = prompt | llm
        
        # Ask the AI
        answer = chain.invoke({"context": context, "question": question})
        
        return answer.content, docs
        
    except Exception as e:
        return f"Error getting answer: {e}", []

def ask_question(question, agents):
    """Main function to process a question"""
    # Step 1: Choose the best agent
    agent_name = choose_best_agent(question, agents)
    agent = agents[agent_name]
    
    # Step 2: Get the answer
    result = get_answer(question, agent)
    if isinstance(result, tuple):
        answer, sources = result
    else:
        answer, sources = result, []
    
    # Step 3: Display the result
    print(f"\n📝 Answer from {agent_name}:")
    print("=" * 50)
    print(answer)
    
    if sources:
        print(f"\n📚 Based on {len(sources)} sources from: {agent['pdf_file']}")
    
    return answer

def show_sample_questions():
    """Show example questions for each agent"""
    samples = {
        "🔒 Privacy Questions": [
            "What personal information does Lucid Motors collect?",
            "How long is my data kept?",
            "What are my privacy rights?"
        ],
        "🔋 Charging Questions": [
            "What are the charging fees?", 
            "How do I pay for charging?",
            "What if charging equipment breaks?"
        ],
        "📶 Connectivity Questions": [
            "What connectivity services are available?",
            "How is my car data protected?", 
            "What if services are discontinued?"
        ],
        "🛡️ Warranty Questions": [
            "What does the warranty cover?",
            "How long is the battery warranty?",
            "What voids the warranty?"
        ]
    }
    
    print("\n💡 Sample Questions:")
    for category, questions in samples.items():
        print(f"\n{category}:")
        for i, q in enumerate(questions, 1):
            print(f"  {i}. {q}")

def main():
    """Main program"""
    print("🚗 SIMPLE LUCID MOTORS POLICY ASSISTANT")
    print("=" * 50)
    
    # Step 1: Check everything is ready
    if not check_requirements():
        print("\n❌ Setup incomplete. Please fix the issues above and try again.")
        return
    
    print("\n✅ All requirements met!")
    
    # Step 2: Create the agents (this takes a few minutes)
    agents = setup_agents()
    
    if not agents:
        print("\n❌ No agents could be created. Check your PDF files.")
        return
    
    print(f"\n🎉 SUCCESS! Created {len(agents)} specialized agents:")
    for name in agents:
        print(f"  ✅ {name}")
    
    # Step 3: Interactive question-answering
    print("\n" + "=" * 50)
    print("💬 ASK QUESTIONS ABOUT LUCID MOTORS POLICIES")
    print("Type 'help' for examples, 'quit' to exit")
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
                show_sample_questions()
                continue
            
            # Process the question
            ask_question(question, agents)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()