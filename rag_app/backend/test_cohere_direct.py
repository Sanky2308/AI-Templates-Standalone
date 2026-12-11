import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("COHERE_API_KEY")

from pdf2image import convert_from_path
import base64
from io import BytesIO

def to_data_uri(pil_image):
    buffered = BytesIO()
    pil_image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{img_str}"

pdf_path = "/Users/sarthakkapaliya/Projects/2026 AI/The-AI-Templates/ExtractBench/dataset/docs/short/utah_fleet_rate_schedule_fy2024_corrupted.pdf"
try:
    page = convert_from_path(pdf_path, dpi=72, first_page=1, last_page=1)[0]
    uri = to_data_uri(page)

    response = requests.post(
        "https://api.cohere.com/v2/parse",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": "parse",
            "document": {
                "type": "image_url",
                "image_url": uri
            },
            "output_format": "blocks"
        }
    )
    print("Status:", response.status_code)
    print("Response:", response.text)
except Exception as e:
    print("Error:", e)
