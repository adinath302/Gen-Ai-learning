# to load websites
from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/in/shop/buy-mac/macbook-air/13-inch-starlight-m5-chip-10-core-cpu-8-core-gpu-16gb-memory-512gb-storage"
data = WebBaseLoader(
    url,
    header_template={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    },
)

docs = data.load()

print("Document loaded", len(docs))
print(docs[0].page_content)
