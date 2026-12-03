from pypdf import PdfReader

def load_pdf(path):
    reader=PdfReader(path)
    text =""
    for page in reader.pages:
        text+=page.extract_text()
    return text

if __name__=="__main__":
    text=load_pdf("/Users/ekanshbannsal/Downloads/genai-3-12-26/sample.pdff/sample.pdf")
    print(text[0:300])
