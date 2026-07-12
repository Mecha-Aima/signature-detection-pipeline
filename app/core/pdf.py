from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import fitz
from PIL import Image


def rasterize_page_to_pil(pdf_bytes: bytes, page_num: int, dpi: int = 150) -> Image.Image:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        page = document.load_page(page_num)
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def process_pdf_to_images_concurrently(pdf_bytes: bytes, dpi: int = 150) -> List[Image.Image]:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        page_count = document.page_count

    if page_count == 0:
        return []

    max_workers = min(4, page_count)
    results: list[tuple[int, Image.Image]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(rasterize_page_to_pil, pdf_bytes, page_num, dpi): page_num
            for page_num in range(page_count)
        }

        for future in as_completed(futures):
            page_num = futures[future]
            image = future.result()
            results.append((page_num, image))

    results.sort(key=lambda item: item[0])
    return [image for _, image in results]
