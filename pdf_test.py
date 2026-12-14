
import pymupdf

# Open the PDF
doc = pymupdf.open("data/sample.pdf")

# Extract text from each page
for page_number, page in enumerate(doc, start=1):
    text = page.get_text()

    print(f"\n--- Page {page_number} ---")
    print(text)

doc.close()

print("\nPDF text extraction completed!")
