from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from split import split_text

load_dotenv()

def built_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="nomic-embed-text")
    vector_store = InMemoryVectorStore.from_texts(
        texts=[chunks.page_content for chunk in chunks],
        embedding=embeddings
    )
    return vector_store

if __name__ == "__main__":
    chunks = split_text(load_pdf("sample.pdf/student_records.pdf"))
    store = built_vector_store(chunks)
    print(store)