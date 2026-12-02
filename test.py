from pypdf import PdfReader
from PIL import Image

reader = PdfReader("/Users/kavyasrivastava/Sem3/GenAi/lec02-12-26/sample/scanned.pdf")
print(len(reader.pages))

for page in reader.pages:
    text = page.extract_text()
    print(text)