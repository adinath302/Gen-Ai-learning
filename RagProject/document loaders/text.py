# to load docs
from pathlib import Path
from langchain_community.document_loaders import TextLoader

# file path from the data which come to the llm
file_path = Path(__file__).parent / "notes.txt"
data = TextLoader(str(file_path), encoding="utf-8")
docs = data.load()

print(docs[0].page_content)
print(len(docs))
