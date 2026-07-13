from PIL import Image
from app.core.pdf import rasterize_page_to_pil, process_pdf_to_images_concurrently

def test_rasterize_page_to_pil(mock_pdf):
    image = rasterize_page_to_pil(mock_pdf, page_num=0, dpi=150)
    assert isinstance(image, Image.Image)
    assert image.width > 0
    assert image.height > 0

def test_concurrent_pdf_processing(mock_pdf):
    images = process_pdf_to_images_concurrently(mock_pdf, dpi=150)
    assert isinstance(images, list)
    assert len(images) == 2
    for image in images:
        assert isinstance(image, Image.Image)
