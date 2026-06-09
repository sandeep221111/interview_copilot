import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1. ENVIRONMENT VARIABLES
# Load environment variables from .env file (e.g., API keys)
load_dotenv()

# 2. DOCUMENT LOADING
# Load the raw candidate profile text data into LangChain Document format
loader = TextLoader("my_profile.txt")
documents = loader.load()

print("\n📝 Loaded Document Content:")
print(documents[0].page_content)

# 3. TEXT SPLITTING (CHUNKING)
# Split the document into smaller chunks of 150 characters with a 20-character overlap
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
chunks = splitter.split_documents(documents)

print("\n📄 Sample Chunk:")
print(chunks[0].page_content)

# 4. EMBEDDINGS AND RETRIEVERS SETUP
# Initialize the Hugging Face embedding model for vector semantic search
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# B. Vector Store (Chroma) - Store chunks as vector embeddings for semantic retrieval
vector_store = Chroma.from_documents(chunks, embeddings_model)
# Configure vector retriever to fetch the top 2 most semantically similar chunks
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# C. Keyword Store (BM25) - Create a keyword-based retriever for exact word matching
bm25_retriever = BM25Retriever.from_documents(chunks, k=2)

print("\n🗄️ Chroma DB and BM25 Retriever created successfully!")
print("✅ Step 4 completed successfully!")


# 5. CUSTOM HYBRID SEARCH MANAGER FUNCTION
def hybrid_context_retriever(query_input):
    # If the input is incoming from the history wrapper as a dictionary, extract the text string
    if isinstance(query_input, dict):
        query = query_input.get("question", "")
    else:
        query = query_input

    # Return an empty list if the query is blank
    if not query:
        return []

    # A. Retrieve semantically similar chunks from Vector DB
    vector_docs = vector_retriever.invoke(query)
    
    # B. Retrieve exact keyword matches using BM25 search
    bm25_docs = bm25_retriever.invoke(query)
    
    # C. Merge results from both retrievers and eliminate duplicate chunks
    seen_contents = set()
    combined_docs = []
    
    for doc in vector_docs + bm25_docs:
        if doc.page_content not in seen_contents:
            seen_contents.add(doc.page_content)
            combined_docs.append(doc)
            
    return combined_docs


# 6. LLM AND PROMPT SETUP
# Initialize the Groq LLM using Llama 3.1 8B model with moderate temperature for balanced creativity
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.6)

# Define the structured Interviewer Persona system prompt template
template = """
You are an expert AI Technical Interviewer. Your candidate is Sandeep Sharma.
Based on the candidate's profile context and previous chat history provided below, conduct a structured and helpful mock interview.

Candidate Context:
{context}

Chat History (Use this to remember what you asked before):
{history}

Current Sawaal ya Candidate ka Jawab:
{question}

Instructions:
1. If the user says 'start', look at their skills (like Python, SQL, Data Science, Advanced RAG) and ask ONE sharp, relevant technical interview question to begin.
2. If the user provides an answer to your question, evaluate it strictly but politely. Mention what was good and what can be improved (Strengths/Weaknesses), and then ask the NEXT question.
3. Keep the tone professional, encouraging, and conversational. Speak in clear English.
4. Strictly ask only ONE question at a time. Do not dump multiple questions.

Response:
"""

prompt = ChatPromptTemplate.from_template(template)

# Build the LangChain Expression Language (LCEL) Chain
# Maps inputs -> Formats prompt -> Executes LLM inference -> Parses output string
copilot_chain = (
    {
        "context": hybrid_context_retriever, 
        "question": RunnablePassthrough(),
        "history": lambda x: x.get("history", "")
    }
    | prompt
    | llm
    | StrOutputParser()
)

print("\n🤖 LLM and Interviewer Prompt Chain is ready!")
print("✅ Step 6 completed successfully!")

# Global dictionary to maintain conversational state across sessions
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# Wrap the core execution chain with dynamic session message history tracking
copilot_chain_with_history = RunnableWithMessageHistory(
    copilot_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)


# 7. LIVE INTERVIEW LOOP
print("\n========================================================")
print("🤖 Copilot: Hello Sandeep! I am your AI Technical Interviewer.")
print("I will ask questions based entirely on your professional profile.")
print("Type 'start' whenever you are ready. (Or type 'exit' to quit the session)")
print("========================================================\n")

while True:
    # Capture candidate input from the terminal terminal
    user_input = input("\n👤 Sandeep: ")
    
    # Graceful exit condition
    if user_input.lower() == 'exit':
        print("\n🤖 Copilot: Best of luck for your upcoming interviews Sandeep! Session ended. 👍")
        break
        
    # Handle accidental blank line submissions
    if user_input.strip() == "":
        continue
        
    # Invoke the memory-enabled hybrid RAG pipeline
    response = copilot_chain_with_history.invoke(
        {"question": user_input},
        config={"configurable": {"session_id": "sandeep_interview_1"}}
    )
    
    # Stream the interviewer's evaluated response back to the user
    print(f"\n🤖 Copilot: {response}")
