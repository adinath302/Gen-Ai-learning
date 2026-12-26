#load pdf
#split chunks
#create embeddings
#store into chroma

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
# for text spliting/chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter
# for creating embeddings 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# to store embeddings into vector database
from langchain_community.vectorstores import Chroma
# to access .env file
from dotenv import load_dotenv

load_dotenv()

# to say where to save the file(chroma-db)
db_dir = Path(__file__).resolve().parent / "chroma-db"

# to access the document file 
file_path = Path(__file__).parent / "document loaders/Elon.pdf"
Filedata = PyPDFLoader(str(file_path))

# create document object
docs = Filedata.load()

# document splitting / chunking function
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# here it created the actual chunks
chunks = splitter.split_documents(docs)

# to create embeddings 
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-002")

# to create the vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=str(db_dir)
)