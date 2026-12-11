import re
import logfire
from collections import Counter
from app.config import settings
from app.services.llm import get_client
import base64
from io import BytesIO

def _strip_trailing_digits(text: str) -> str:
    """Normalize text by stripping trailing digits (page numbers)."""
    return re.sub(r'\s*\d+\s*$', '', text).strip()

def clean_blocks(blocks: list, file_path: str) -> tuple[list, dict]:
    """
    Post-parse cleaner pipeline.
    Returns (cleaned_blocks, qa_report).
    """
    if not blocks:
        return [], {}
        
    qa_report = {
        "empty_or_image_only_pages": [],
        "dropped_boilerplate_blocks": 0,
        "flagged_tables_missing_headers": [],
        "micro_fragments_merged": 0,
        "units_attached": 0,
        "urls_stripped": 0,
    }
    
    with logfire.span("🧹 Post-Parse Cleaning", total_blocks=len(blocks)):
        # --- 1. Fix 3: Table Units ---
        for i, b in enumerate(blocks):
            if b.get("type") == "table":
                for j in range(i - 1, -1, -1):
                    prev = blocks[j]
                    if prev.get("page_number") != b.get("page_number"):
                        break
                    if prev.get("type") == "text":
                        match = re.search(r'(?i)\(in (millions|thousands).*?\)', prev.get("content", ""))
                        if match:
                            unit_note = match.group(0)
                            b["content"] = f"{unit_note}\n{b.get('content', '')}"
                            if "description" in b:
                                b["description"] = f"{unit_note}\n{b['description']}"
                            qa_report["units_attached"] += 1
                            break

        # --- 2. Fix 2 & 8: Merge micro-fragments ---
        merged_blocks = []
        skip_indices = set()
        for i in range(len(blocks)):
            if i in skip_indices:
                continue
                
            b = blocks[i]
            if b.get("type") == "text":
                content = b.get("content", "").strip()
                if len(content) < 80:
                    if content.startswith("#") and i + 1 < len(blocks) and blocks[i+1].get("page_number") == b.get("page_number"):
                        # Merge forward
                        blocks[i+1]["content"] = f"{content}\n{blocks[i+1].get('content', '')}"
                        blocks[i+1]["merged_from"] = blocks[i+1].get("merged_from", []) + [i]
                        qa_report["micro_fragments_merged"] += 1
                        continue # Drop this block
                    elif merged_blocks and merged_blocks[-1].get("page_number") == b.get("page_number"):
                        # Merge backward
                        merged_blocks[-1]["content"] += f"\n{content}"
                        merged_blocks[-1]["merged_from"] = merged_blocks[-1].get("merged_from", []) + [i]
                        qa_report["micro_fragments_merged"] += 1
                        continue # Drop this block
            
            merged_blocks.append(b)
            
        blocks = merged_blocks

        # --- 3. Fix 1 (Part A): Drop pure numeric blocks ---
        non_numeric_blocks = []
        for b in blocks:
            if b.get("type") == "text" and re.fullmatch(r'\d+', b.get("content", "").strip()):
                qa_report["dropped_boilerplate_blocks"] += 1
                continue
            non_numeric_blocks.append(b)
        blocks = non_numeric_blocks

        # --- 4. Fix 1 (Part B): Drop Boilerplate (>30% freq or regex) ---
        page_counts = len(set(b.get("page_number") for b in blocks if b.get("page_number")))
        threshold = max(3, int(page_counts * 0.30))
        
        page_texts = set()
        for b in blocks:
            if b.get("type") == "text":
                norm = _strip_trailing_digits(b.get("content", ""))
                page_num = b.get("page_number")
                if norm and page_num:
                    page_texts.add((page_num, norm))
                    
        text_page_freq = Counter([text for _, text in page_texts])
        
        header_footer_regex = re.compile(r'^(Annual Financial Report|City of Toronto|Consolidated FS|Statistical Information).*', re.IGNORECASE)
        
        final_blocks = []
        for b in blocks:
            if b.get("type") == "text":
                norm = _strip_trailing_digits(b.get("content", ""))
                if (norm and text_page_freq[norm] > threshold) or header_footer_regex.match(norm):
                    qa_report["dropped_boilerplate_blocks"] += 1
                    continue
            final_blocks.append(b)
        blocks = final_blocks

        # --- 5. Fix 7: Fabricated URLs ---
        for b in blocks:
            if b.get("type") == "text":
                original = b.get("content", "")
                stripped = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', original)
                if stripped != original:
                    qa_report["urls_stripped"] += 1
                    b["content"] = stripped

        # --- 6. Fix 6 & QA Report: Empty/Image-only pages ---
        page_char_counts = Counter()
        for b in blocks:
            if b.get("type") == "text":
                page_char_counts[b.get("page_number")] += len(b.get("content", ""))
            elif b.get("type") == "table":
                page_char_counts[b.get("page_number")] += len(b.get("content", ""))
                
        all_pages = set(b.get("page_number") for b in blocks if b.get("page_number"))
        if file_path:
            for page_num in sorted(all_pages):
                if page_char_counts[page_num] < 50:
                    qa_report["empty_or_image_only_pages"].append(page_num)
                    logfire.info(f"Page {page_num} has <50 chars. (VLM disabled)")
                        
        # Table structural check
        for b in blocks:
            if b.get("type") == "table":
                html = b.get("html") or b.get("content", "") 
                if "<tr>" in html or "HTML:" in html or "<table" in html.lower():
                    try:
                        from bs4 import BeautifulSoup
                        soup = BeautifulSoup(html, "html.parser")
                        rows = soup.find_all("tr")
                        if len(rows) > 1:
                            def count_cells(row):
                                return sum(int(cell.get("colspan", 1)) for cell in row.find_all(["th", "td"]))
                            
                            header_cells = count_cells(rows[0])
                            for r in rows[1:]:
                                if count_cells(r) < header_cells:
                                    qa_report["flagged_tables_missing_headers"].append(b.get("page_number"))
                                    break
                    except Exception:
                        pass
        
        blocks.sort(key=lambda x: (x.get("page_number", 0), x.get("type", "")))
        logfire.info(f"✅ Cleaned blocks: {len(blocks)} (Dropped {qa_report['dropped_boilerplate_blocks']} boilerplate, merged {qa_report['micro_fragments_merged']})")

    return blocks, qa_report
