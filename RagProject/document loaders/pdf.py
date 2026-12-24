from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
# from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# here i get the pdf from Elon.pdf
pdf_path = Path(__file__).parent / "Elon.pdf"
data = PyPDFLoader(str(pdf_path))

# it create a it creates a list of docs
docs = data.load()

# here i split the docs into chunks using resursive
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=10)

# here i use the splitter method to chunk the data
chunks = splitter.split_documents(docs)

print(len(chunks))
print(chunks[2].page_content)
