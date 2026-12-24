# To load docs
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

# it chunk the text of 10 charactor each 
spliter = CharacterTextSplitter(chunk_size=10, chunk_overlap=1, separator="")

# file path from the data which come to the llm
file_path = Path(__file__).parent / "notes.txt"
data = TextLoader(str(file_path), encoding="utf-8")
docs = data.load()

chunks = spliter.split_documents(docs)
for i in chunks:
    print(i.page_content)
    print()
    print()
    print()
