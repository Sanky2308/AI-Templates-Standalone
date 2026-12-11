import json
import os
import requests
import base64
from io import BytesIO
from pdf2image import convert_from_path

pdf_path = "../data/parse_test/layout/2602.19961v1_p1.pdf"
page = convert_from_path(pdf_path, dpi=150, first_page=1, last_page=1)[0]
buf = BytesIO()
page.thumbnail((1536, 1536))
if page.mode != "RGB":
    page = page.convert("RGB")
page.save(buf, format="WEBP", quality=90)
uri = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()
page.close()

api_key = os.getenv("COHERE_API_KEY")
response = requests.post(
    "https://api.cohere.com/v2/parse",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    },
    json={
        "model": "parse-v5.0",
        "document": {
            "type": "image_url",
            "image_url": uri
        },
        "output_format": "blocks"
    }
)
resp = response.json()
print("Cohere response keys:", resp.keys())
if "pages" in resp and len(resp["pages"]) > 0:
    blocks = resp["pages"][0].get("blocks", [])
    if len(blocks) > 0:
        print(json.dumps(blocks[0], indent=2))
        if len(blocks) > 1:
            print(json.dumps(blocks[1], indent=2))
