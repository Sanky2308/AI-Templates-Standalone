import os
import requests
import base64

# Use an empty 10x10 webp image base64
dummy_webp = "UklGRjoAAABXRUJQVlA4IC4AAACyAgCdASoKAAoAAUAmJaQAA3AA/v3T/gTj/9v2oAAA"
uri = "data:image/webp;base64," + dummy_webp

# Load .env
env_dict = {}
with open(".env") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env_dict[k] = v.strip("'\"")

api_key = env_dict.get("COHERE_API_KEY")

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

if response.status_code == 200:
    resp = response.json()
    blocks = resp.get("pages", [{}])[0].get("blocks", [])
    import json
    print(json.dumps(blocks, indent=2))
else:
    print("Error:", response.status_code, response.text)
