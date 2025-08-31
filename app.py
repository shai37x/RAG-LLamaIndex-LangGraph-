import os
from llama_index.core import SimpleDirectoryReader,VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from langgraph.graph import StateGraph,END 
from langchain.schema import HumanMessage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chromadb import PersistentClient
from llama_index.llms.groq import Groq
from dotenv import load_dotenv

load_dotenv()

# LangSmith settings
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "RAG_LIndex"
api_key = os.getenv("LANGCHAIN_API_KEY")
if api_key:
    os.environ["LANGCHAIN_API_KEY"] = api_key
else:
    raise ValueError("⚠️ Set LANGCHAIN_API_KEY in your environment!")


# ----- Setup LlamaIndex -----
docs=SimpleDirectoryReader("data").load_data() # Loading the data
client = PersistentClient(path="./chroma_db")  # Dir Pathe setting to save the Vector DB for Data Retrival

chroma_collection=client.get_or_create_collection("rag_collection")
vector_store=ChromaVectorStore(chroma_collection=chroma_collection)

# HuggingFace Embedding Model
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

index=VectorStoreIndex.from_documents(
    documents=docs,vector_store=vector_store,embed_model=embed_model
    )
retriver=index.as_retriever()

groq_api_key=os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("⚠️ Set GROQ_API_KEY in your environment!")

groq_client = Groq(
    model="llama-3.1-8b-instant",   # pick any Groq-supported model
    api_key=groq_api_key
)

# ----- LangGraph Integration -----

class State(dict):
    question:str
    context:str
    answer:str

# Node 1: Retrieve docs
def retriver_node(state:State):
    retrived=retriver.retrieve(state["question"])
    context="\n".join([r.node.get_content() for r in retrived])
    state["context"]=context
    return state

# Node 2: Generate with Groq LLM
def completion_node(state: State):
    system_instructions= (
        """You answer questions using ONLY the personal documents in Context.  
        If the answer is not in the Context, reply: "I don't know based on the provided context."  
        Always answer as a personal profile assistant for someone wanting to know about this person.  
        Never use outside knowledge."""

    )
    prompt = f"{system_instructions}\n\nQuestion: {state['question']}\nContext: {state['context']}\nAnswer:"
    response = groq_client.complete(prompt)
    state["answer"] = response.text
    return state

# ----- Build Graph -----

graph=StateGraph(State)
graph.add_node("retriver",retriver_node)
graph.add_node("generator",completion_node)

graph.set_entry_point("retriver")
graph.add_edge("retriver","generator")
graph.add_edge("generator",END)

# ----- Run -----
app=graph.compile()
final_state=app.invoke({"question":"what your name?"})
print("Answer\n",final_state["answer"])