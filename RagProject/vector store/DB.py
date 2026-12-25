from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# to load api keys
load_dotenv()

from langchain_core.documents import Document

# these are the docs to create embeddings of
docs = [
    Document(
        page_content="Python is widely used in Artificial Intelligence.",
        metadata={"source": "AI_book"},
    ),
    Document(
        page_content="Pandas is used for data analysis in Python.",
        metadata={"source": "DataScience_book"},
    ),
    Document(
        page_content="Neural networks are used in deep learning.",
        metadata={"source": "DL_book"},
    ),
]

embedding_model = GoogleGenerativeAIEmbeddings()

# Creating Vector store where we specify the document and the embedding model and where to save 
vectorStore = Chroma.from_documents(
    documents = docs,
    embedding=embedding_model,
    # directery to save it
    persist_directory="chroma-db"
)

# result = 