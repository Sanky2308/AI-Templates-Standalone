import os
import sys
from app.ingestion.processor import process_file

def test_llama_parse(pdf_path: str):
    print(f"Testing LlamaParse on {pdf_path}...")
    filename = os.path.basename(pdf_path)
    # Using 'llamaparse' as parser_type and force=True to re-parse and store chunks
    result = process_file(
        file_path=pdf_path, 
        filename=filename, 
        source_type="test", 
        parser_type="llamaparse", 
        force=True
    )
    
    print("\nResult:")
    print(result)

if __name__ == "__main__":
    test_file = "uploads/test2.pdf"
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        
    if not os.path.exists(test_file):
        print(f"File not found: {test_file}")
        sys.exit(1)
        
    test_llama_parse(test_file)
