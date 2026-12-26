from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from pathlib import Path

# to load api keys
load_dotenv()

# to say where to save the file(chroma-db)
db_dir = Path(__file__).resolve().parent.parent / "chroma-db"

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

# created embeddings of the docs
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# Creating Vector store where we specify the document and the embedding model and where to save
vectorStore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    # directery to save it
    persist_directory=str(db_dir),
)


# retriver to get the response from the vector-store
result = vectorStore.similarity_search("what is used for data analysis ?", k=2)

for r in result:
    print(r.page_content)
    print(r.metadata
    )

retriver = vectorStore.as_retriever()

docs = retriver.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)