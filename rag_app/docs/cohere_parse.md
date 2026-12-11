---

title: Document Parsing - quickstart
slug: v2/docs/parse-quickstart
description: A quickstart guide for parsing documents with Cohere's Parse model (v2 API).
image:
type: fileId
value: file:assets/images/f1cc130-cohere\_meta\_image.jpg
keywords: Cohere, document parsing, vision language model, PDF parsing, parse
-----------------------------------------------------------------------------

## About the Parse API

Cohere's Parse model converts unstructured enterprise documents (PDFs, images, slides) into structured Markdown output. It extracts text, tables, lists, forms, images, captions, and bounding box coordinates.

This quickstart guide shows you how to parse a document image with the Parse endpoint.

<Steps>
  ## Setup

  First, install the Cohere Python SDK with the following command.

  ```bash
  pip install -U cohere
  ```

  Next, import the library and create a client.

  <Tabs>
    <Tab title="Cohere Platform">
      ```python PYTHON
      import cohere

      co = cohere.ClientV2(
          "COHERE_API_KEY"
      )  # Get your free API key here: https://dashboard.cohere.com/api-keys
      ```
    </Tab>

    <Tab title="Private Deployment">
      ```python PYTHON
      import cohere

      co = cohere.ClientV2(
          api_key="",  # Leave this blank
          base_url="<YOUR_DEPLOYMENT_URL>",
      )
      ```
    </Tab>

    <Tab title="SageMaker">
      ```python PYTHON
      import cohere

      co = cohere.SagemakerClientV2(
          aws_region="AWS_REGION",
          aws_access_key="AWS_ACCESS_KEY_ID",
          aws_secret_key="AWS_SECRET_ACCESS_KEY",
          aws_session_token="AWS_SESSION_TOKEN",
      )
      ```
    </Tab>
  </Tabs>

  ## Prepare the Document

  Parse accepts documents as base64-encoded data URIs. Convert your image to a data URI.

  ```python PYTHON
  import base64

  with open("document.png", "rb") as f:
      b64 = base64.b64encode(f.read()).decode("utf-8")

  data_uri = f"data:image/png;base64,{b64}"
  ```

  ## Parse the Document

  Pass the document to the Parse endpoint. By default, the response contains Markdown output.

  <Tabs>
    <Tab title="Cohere Platform">
      ```python PYTHON
      response = co.parse(
          model="parse-v5.0",
          document={"type": "image_url", "image_url": data_uri},
      )

      for page in response.pages:
          print(page.markdown.content)
      ```
    </Tab>

    <Tab title="Private Deployment">
      ```python PYTHON
      response = co.parse(
          model="parse-v5.0",
          document={"type": "image_url", "image_url": data_uri},
      )

      for page in response.pages:
          print(page.markdown.content)
      ```
    </Tab>

    <Tab title="SageMaker">
      ```python PYTHON
      response = co.parse(
          model="YOUR_ENDPOINT_NAME",
          document={"type": "image_url", "image_url": data_uri},
      )

      for page in response.pages:
          print(page.markdown.content)
      ```
    </Tab>
  </Tabs>

  ## Blocks Output

  To get structured content blocks, set `output_format` to `"blocks"`. Each block has a `type` (e.g. `text`, `table`) with type-specific fields including bounding boxes for tables.

  ```python PYTHON
  response = co.parse(
      model="parse-v5.0",
      document={"type": "image_url", "image_url": data_uri},
      output_format="blocks",
  )

  for page in response.pages:
      for block in page.blocks:
          if block.type == "text":
              print(block.text.content)
          elif block.type == "table":
              print(f"[Table] bbox={block.table.bounding_box}")
              print(block.table.html)
              print(block.table.description)
          print()
  ```
</Steps>

## Further Resources

* [Parse model documentation](/docs/parse)
* [SageMaker notebook](https://github.com/cohere-ai/cohere-developer-experience/blob/main/notebooks/sagemaker/Parse%20Models.ipynb)


---

title: Document Parsing - quickstart
slug: v2/docs/parse-quickstart
description: A quickstart guide for parsing documents with Cohere's Parse model (v2 API).
image:
type: fileId
value: file:assets/images/f1cc130-cohere\_meta\_image.jpg
keywords: Cohere, document parsing, vision language model, PDF parsing, parse
-----------------------------------------------------------------------------

## About the Parse API

Cohere's Parse model converts unstructured enterprise documents (PDFs, images, slides) into structured Markdown output. It extracts text, tables, lists, forms, images, captions, and bounding box coordinates.

This quickstart guide shows you how to parse a document image with the Parse endpoint.

<Steps>
  ## Setup

  First, install the Cohere Python SDK with the following command.

  ```bash
  pip install -U cohere
  ```

  Next, import the library and create a client.

  <Tabs>
    <Tab title="Cohere Platform">
      ```python PYTHON
      import cohere

      co = cohere.ClientV2(
          "COHERE_API_KEY"
      )  # Get your free API key here: https://dashboard.cohere.com/api-keys
      ```
    </Tab>

    <Tab title="Private Deployment">
      ```python PYTHON
      import cohere

      co = cohere.ClientV2(
          api_key="",  # Leave this blank
          base_url="<YOUR_DEPLOYMENT_URL>",
      )
      ```
    </Tab>

    <Tab title="SageMaker">
      ```python PYTHON
      import cohere

      co = cohere.SagemakerClientV2(
          aws_region="AWS_REGION",
          aws_access_key="AWS_ACCESS_KEY_ID",
          aws_secret_key="AWS_SECRET_ACCESS_KEY",
          aws_session_token="AWS_SESSION_TOKEN",
      )
      ```
    </Tab>
  </Tabs>

  ## Prepare the Document

  Parse accepts documents as base64-encoded data URIs. Convert your image to a data URI.

  ```python PYTHON
  import base64

  with open("document.png", "rb") as f:
      b64 = base64.b64encode(f.read()).decode("utf-8")

  data_uri = f"data:image/png;base64,{b64}"
  ```

  ## Parse the Document

  Pass the document to the Parse endpoint. By default, the response contains Markdown output.

  <Tabs>
    <Tab title="Cohere Platform">
      ```python PYTHON
      response = co.parse(
          model="parse-v5.0",
          document={"type": "image_url", "image_url": data_uri},
      )

      for page in response.pages:
          print(page.markdown.content)
      ```
    </Tab>

    <Tab title="Private Deployment">
      ```python PYTHON
      response = co.parse(
          model="parse-v5.0",
          document={"type": "image_url", "image_url": data_uri},
      )

      for page in response.pages:
          print(page.markdown.content)
      ```
    </Tab>

    <Tab title="SageMaker">
      ```python PYTHON
      response = co.parse(
          model="YOUR_ENDPOINT_NAME",
          document={"type": "image_url", "image_url": data_uri},
      )

      for page in response.pages:
          print(page.markdown.content)
      ```
    </Tab>
  </Tabs>

  ## Blocks Output

  To get structured content blocks, set `output_format` to `"blocks"`. Each block has a `type` (e.g. `text`, `table`) with type-specific fields including bounding boxes for tables.

  ```python PYTHON
  response = co.parse(
      model="parse-v5.0",
      document={"type": "image_url", "image_url": data_uri},
      output_format="blocks",
  )

  for page in response.pages:
      for block in page.blocks:
          if block.type == "text":
              print(block.text.content)
          elif block.type == "table":
              print(f"[Table] bbox={block.table.bounding_box}")
              print(block.table.html)
              print(block.table.description)
          print()
  ```
</Steps>

## Further Resources

* [Parse model documentation](/docs/parse)
* [SageMaker notebook](https://github.com/cohere-ai/cohere-developer-experience/blob/main/notebooks/sagemaker/Parse%20Models.ipynb)


---

title: Document Parsing - best practices
slug: v2/docs/parse-best-practices
description: >-
Best practices for image format, resolution, and throughput when using the
Cohere Parse API.
image:
type: fileId
value: file:assets/images/f1cc130-cohere\_meta\_image.jpg
keywords: Cohere, document parsing, parse, image format, best practices, throughput
-----------------------------------------------------------------------------------

## Quick Recommendations

| Use Case                               | Format         | Resize                | Notes                                 |
| -------------------------------------- | -------------- | --------------------- | ------------------------------------- |
| General Parsing (recommended)          | WebP 90        | 2048/1536px long side | Good balance for most workloads       |
| Tables, financial, high precision docs | PNG or JPEG 95 | 2048px long side      | Preserves fine lines and cell borders |

**For throughput**: resize to 1536px on the long side before sending. Minimal loss in parsing quality while significantly improving throughput.

## Resize and Convert

The key operation is `thumbnail` which resizes in-place while preserving aspect ratio:

```python PYTHON
from PIL import Image

IMG_MAX_SIZE = 2048

with Image.open("page.png") as img:
    img.thumbnail(
        (IMG_MAX_SIZE, IMG_MAX_SIZE), Image.Resampling.LANCZOS
    )
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save("page.webp", format="WEBP", quality=90)
```

## Send a Parse Request

```python PYTHON
import os
import base64
import cohere

co = cohere.ClientV2(
    "COHERE_API_KEY"
)  # Get your free API key here: https://dashboard.cohere.com/api-keys

with open("page.webp", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

data_uri = f"data:image/webp;base64,{b64}"

response = co.parse(
    model="parse-v5.0",
    document={"type": "image_url", "image_url": data_uri},
)

for page in response.pages:
    print(page.markdown.content)
```
