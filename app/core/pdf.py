# app/core/pdf.py
#
# TODO: Implement PyMuPDF concurrent PDF pages rasterizer:
#
# Functions to implement:
#
# 1. rasterize_page_to_pil(pdf_bytes: bytes, page_num: int, dpi: int = 150) -> Image.Image:
#    - Open PDF document using fitz.open(stream=pdf_bytes, filetype="pdf").
#    - Select the specific page by page_num.
#    - Calculate zoom matrix matching the target DPI (zoom_factor = dpi / 72.0).
#    - Render page to a pixmap using matrix.
#    - Convert pixmap bytes to a PIL Image (RGB format) and return it.
#
# 2. process_pdf_to_images_concurrently(pdf_bytes: bytes, dpi: int = 150) -> list[Image.Image]:
#    - Open the PDF and read total page count.
#    - Utilize concurrent.futures.ThreadPoolExecutor to parallelize page rasterization.
#    - Submit 'rasterize_page_to_pil' tasks for each page index.
#    - Collate, order by page number, and return list of PIL Images.
