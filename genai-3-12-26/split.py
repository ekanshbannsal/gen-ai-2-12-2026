from langchain_text_splitters import RecursiveCharacterTextSplitter
from load_pdf import load_pdf

def split_text(text):
    splitter=RecursiveCharacterTextSplitter(chunk_size=100 , chunk_overlap=20)
    chunks=splitter.create_document([text])    
    return chunks

if __main__ == " __main__":
    chunks=split_text(load.pdf("/Users/ekanshbannsal/Downloads/genai-3-12-26/sample.pdff/sample.pdf"))
    print(len(chunks))
    print(chunks[0].page.content)