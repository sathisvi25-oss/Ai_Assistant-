import os
from dotenv import load_dotenv

# -----------------------------------
# LOAD ENVIRONMENT VARIABLES
# -----------------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file!")

# -----------------------------------
# IMPORTS
# -----------------------------------
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate


# -----------------------------------
# CONFIGURATION
# -----------------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

FAISS_DB_PATH = "faiss_db"


# -----------------------------------
# PROCESS PDF
# -----------------------------------
def process_pdf(pdf_path):

    # Load PDF
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    # Split Text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(documents)

    print(f"Total Chunks: {len(docs)}")

    # Embedding Model
    embedding = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME
    )

    # Create FAISS Vector Store
    vectorstore = FAISS.from_documents(
        docs,
        embedding
    )

    # Save Vector Database
    vectorstore.save_local(FAISS_DB_PATH)

    return vectorstore


# -----------------------------------
# LOAD VECTOR DATABASE
# -----------------------------------
def load_vectorstore():

    if not os.path.exists(FAISS_DB_PATH):

        raise FileNotFoundError(
            "FAISS database not found. Please upload a PDF first."
        )

    embedding = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME
    )

    vectorstore = FAISS.load_local(
        FAISS_DB_PATH,
        embedding,
        allow_dangerous_deserialization=True
    )

    return vectorstore


# -----------------------------------
# ASK QUESTION
# -----------------------------------
def ask_question(question):

    # Load Vector Store
    vectorstore = load_vectorstore()

    # Retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    # Retrieve Documents
    retrieved_docs = retriever.invoke(question)

    # Format Context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Gemini Model
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        google_api_key=GOOGLE_API_KEY
    )

    # Prompt Template
    prompt = ChatPromptTemplate.from_template(
        """
You are an AI Book Assistant.

Answer ONLY from the provided context.

If the answer is not available in the context,
say:
"I don't know based on the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    # Final Prompt
    final_prompt = prompt.format(
        context=context,
        question=question
    )

    # Generate Response
    response = llm.invoke(final_prompt)

    return response.content