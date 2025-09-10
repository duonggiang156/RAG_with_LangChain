from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import  requests


load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")


if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = api_key

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# response = model.invoke("Hello from LangSmith tracing!")
# print(response.content)


# DOCUMENTS AND DOCUMENT LOADERS

### TỰ TẠO DOCUMENTS
# documents = [
#     Document(
#         page_content="Chó là người bạn đồng hành tuyệt vời, nổi tiếng vì lòng trung thành và sự thân thiện.",
#         metadata={"source": "tai-lieu-thu-cung"},
#     ),
#     Document(
#         page_content="Mèo là loài vật nuôi độc lập và thường thích có không gian riêng.",
#         metadata={"source": "tai-lieu-thu-cung"},
#     ),
# ]

file_path = "/home/giangdx/test/test/luat29.pdf"
loader = PyPDFLoader(file_path)
# Đọc theo từng trang của file PDF
docs = loader.load()

print(docs[68].page_content)

#print(len(docs)) --> 0>68

# print(f"{docs[0].page_content[:200]}\n")
# print(docs[0].metadata)


# --- CHUNKING ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True
)

all_splits = text_splitter.split_documents(docs)
#print(len(all_splits))
#print(all_splits[0].page_content)
texts = [doc.page_content for doc in all_splits[:2]]

print(texts)

# --- EMBEDDING ---
#embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# vector_1 = embeddings.embed_query(all_splits[0].page_content)
# vector_2 = embeddings.embed_query(all_splits[1].page_content)
# assert len(vector_1) == len(vector_2)
# print(f"Generated vectors of length {len(vector_1)}\n")
# print(vector_1[:10])

url = 'http://101.99.3.94:8080/embed_all'
res = requests.post(url=url, json={"inputs": texts})
res.raise_for_status()

embeddings = res.json()
#print(embeddings)

# --- VECTOR DB -- CHROMA ---
# vector_store = Chroma(
#     collection_name="chroma_db",
#     embedding_function=embeddings,
#     persist_directory="./chroma_langchain_db",
# )

# ids = vector_store.add_documents(documents=all_splits)

# results = vector_store.similarity_search(
#     "How many distribution centers does Nike have in the US?",
#     k = 2
# )

