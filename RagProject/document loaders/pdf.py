from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

pdf_path = Path(__file__).parent / "Elon.pdf"
data = PyPDFLoader(str(pdf_path))

docs = data.load()

print(docs[803])
print(len(docs))