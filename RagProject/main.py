import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader

# this to load text from notes.py
# from langchain_community.document_loaders import TextLoader
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate

# for text spliting/chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

# get the llm from langchain
from langchain_groq import (
    ChatGroq,
)

# by using this you can access all the .env file in this main.py file
load_dotenv()


# document loader
file_path = Path(__file__).parent / "document loaders/Elon.pdf"
# file_path = Path(__file__).parent / "document loaders/notes.txt"
Filedata = PyPDFLoader(str(file_path))
# Filedata = TextLoader(str(file_path), encoding="utf-8")
# create document object
docs = Filedata.load()

# chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

chunks = splitter.split_documents(docs)

# chat prompt templete
templete = ChatPromptTemplate.from_messages(
    [("system", "You are a AI that summarizes the text"), ("human", "{data}")]
)

#  get the llm model
model = ChatGroq(
    model="openai/gpt-oss-120b", temperature=0.3, api_key=os.getenv("GROQ_API_KEY")
)

# takes the data page content and injects it into the {data} placeholder of your prompt template and here i only  passed the 67th page as a context to the llm to response
prompt = templete.format_messages(data=chunks)

# invoke the model
result = model.invoke(prompt)

# print the result
print(result.content)
