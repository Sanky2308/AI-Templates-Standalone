import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "backend"))
from app.ingestion.loaders.pdf import CohereParseParser

file_path = "../data/test/short/real_wyo_Goshen_2024.pdf"
parser = CohereParseParser()
blocks = parser._parse_page(str(Path(file_path).absolute()), 1)
print(json.dumps([b for b in blocks if b['type'] == 'table_cell'] or [{"msg": "no cells"}], indent=2))
