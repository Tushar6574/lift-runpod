"""Utility helpers."""

def get_page_count(pdf_path):
    import pypdfium2
    doc = pypdfium2.PdfDocument(pdf_path)
    count = len(doc)
    doc.close()
    return count
