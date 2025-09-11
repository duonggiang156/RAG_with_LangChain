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


# --- DOCUMENTS AND DOCUMENT LOADERS ---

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

### TỰ TẠO DOCUMENTS
file_path = "/home/giangdx/test/test/luat29.pdf"
loader = PyPDFLoader(file_path)
# Đọc theo từng trang của file PDF
docs = loader.load()


# --- CHUNKING ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    add_start_index=True
)


all_splits = text_splitter.split_documents(docs)
#print(len(all_splits))
#print(all_splits[0].page_content)
texts = [doc.page_content for doc in all_splits]
#print('len text =', len(texts))
#print(texts)

# --- EMBEDDING ---
# # Call API bằng requests
# url = 'http://101.99.3.94:8080/embed'
# res = requests.post(url=url, json={"inputs": texts[:10]})
# res.raise_for_status()

# #print(type(res))

# embeddings = res.json()
# # print('len embed =', len(embeddings))
# # print('len embed[0] =', len(embeddings[0]))
# #print(type(embeddings[0]))

#========================================================================================================================
class CustomEmbeddings:
    def __init__(self, api_url):
        self.api_url = api_url
    
    def embed_documents(self, texts):
        """Embed một list các documents"""
        # Chia nhỏ texts thành các batch để tránh quá tải API
        batch_size = 10
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = requests.post(
                url=self.api_url, 
                json={"inputs": batch}
            )
            response.raise_for_status()
            batch_embeddings = response.json()
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def embed_query(self, text):
        """Embed một query đơn lẻ"""
        response = requests.post(
            url=self.api_url, 
            json={"inputs": [text]}
        )
        response.raise_for_status()
        embeddings = response.json()
        return embeddings[0]

# Tạo custom embedding function
custom_embeddings = CustomEmbeddings('http://101.99.3.94:8080/embed')

#========================================================================================================================

# --- VECTOR DB -- CHROMA ---
vector_store = Chroma(
    collection_name="chroma_db",
    embedding_function=custom_embeddings,
    persist_directory="./chroma_langchain_db",
)

ids = vector_store.add_documents(documents=all_splits)

results = vector_store.similarity_search(
    "Nguyên tắc tổ chức và hoạt động của sàn giao dịch bất động sản?",
    k = 2
)
print(results[0].page_content)
