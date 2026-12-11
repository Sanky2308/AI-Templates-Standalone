from typing import List, Dict, Any
import logfire
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
from app.config import settings

def get_markdown_heading_level(text: str) -> int:
    match = re.match(r'^(#{1,6})\s', text)
    if match:
        return len(match.group(1))
    return 0

def chunk_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Hierarchical Text Splitter with Table Windowing.
    Preserves parent-child hierarchy via markdown headings and chunks tables by rows.
    Returns dictionaries containing the embedded content and associated metadata.
    """
    with logfire.span("✂️ Hierarchical Block Chunking", total_blocks=len(blocks)):
        if not blocks:
            return []

        # Cohere handles up to 512 tokens (~2048 chars). Increase chunk size for better utilization.
        MAX_CHUNK_SIZE = 1800
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_CHUNK_SIZE, 
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = []
        hierarchy: Dict[int, str] = {}
        
        def get_hierarchy_context() -> str:
            levels = sorted(hierarchy.keys())
            if not levels:
                return ""
            return "\n".join(hierarchy[lvl] for lvl in levels) + "\n\n"

        consumed = set()
        n = len(blocks)
        i = 0
        
        while i < n:
            if i in consumed:
                i += 1
                continue
                
            b = blocks[i]
            b_type = b.get("type", "text")
            
            if b_type == "table":
                context_prefix = get_hierarchy_context()
                content = b.get("content", "")
                lines = content.split("\n")
                
                # Detect markdown table
                header_idx = -1
                for idx, line in enumerate(lines):
                    if "|" in line and idx + 1 < len(lines) and "|" in lines[idx+1] and "---" in lines[idx+1]:
                        header_idx = idx
                        break
                        
                is_md_table = header_idx != -1
                
                if is_md_table:
                    pre_table = "\n".join(lines[:header_idx]).strip()
                    header = lines[header_idx]
                    separator = lines[header_idx + 1]
                    data_rows = lines[header_idx + 2:]
                    
                    table_context = context_prefix
                    if pre_table:
                        table_context += pre_table + "\n\n"
                    
                    current_chunk_rows = []
                    current_len = len(table_context) + len(header) + len(separator) + 2
                    
                    for row in data_rows:
                        if not row.strip():
                            continue
                        row_len = len(row) + 1
                        if current_len + row_len > MAX_CHUNK_SIZE and current_chunk_rows:
                            table_text = "\n".join([header, separator] + current_chunk_rows)
                            chunk_content = table_context + table_text
                            chunks.append({
                                "content": chunk_content.strip(),
                                "metadata": {
                                    "block_index": i,
                                    "table_html": b.get("content", ""),
                                    "char_count": len(chunk_content.strip())
                                }
                            })
                            current_chunk_rows = [row]
                            current_len = len(table_context) + len(header) + len(separator) + 2 + row_len
                        else:
                            current_chunk_rows.append(row)
                            current_len += row_len
                            
                    if current_chunk_rows:
                        table_text = "\n".join([header, separator] + current_chunk_rows)
                        chunk_content = table_context + table_text
                        chunks.append({
                            "content": chunk_content.strip(),
                            "metadata": {
                                "block_index": i,
                                "table_html": b.get("content", ""),
                                "char_count": len(chunk_content.strip())
                            }
                        })
                else:
                    # Non-markdown table, split as text
                    full_text = context_prefix + content
                    for sub in splitter.split_text(full_text):
                        if sub.strip():
                            chunks.append({
                                "content": sub.strip(),
                                "metadata": {
                                    "block_index": i,
                                    "table_html": b.get("content", ""),
                                    "char_count": len(sub.strip())
                                }
                            })
                consumed.add(i)
                i += 1
            else:
                # Group text blocks under the same hierarchy
                text_group = []
                start_i = i
                while i < n and blocks[i].get("type", "text") != "table":
                    content = blocks[i].get("content", "").strip()
                    if not content:
                        i += 1
                        continue
                    
                    lines = content.split('\n')
                    lvl = get_markdown_heading_level(lines[0])
                    
                    if lvl > 0 and i > start_i:
                        # Break group on new heading
                        break
                        
                    if lvl > 0:
                        hierarchy[lvl] = lines[0]
                        # Clear deeper levels
                        for k in list(hierarchy.keys()):
                            if k > lvl:
                                del hierarchy[k]
                        
                        rest = "\n".join(lines[1:]).strip()
                        if rest:
                            text_group.append(rest)
                    else:
                        text_group.append(content)
                        
                    consumed.add(i)
                    i += 1
                    
                combined_text = "\n\n".join(text_group)
                if combined_text:
                    context_prefix = get_hierarchy_context()
                    # The text chunks get the context prefix attached
                    for sub in splitter.split_text(combined_text):
                        if sub.strip():
                            chunk_content = context_prefix + sub.strip()
                            chunks.append({
                                "content": chunk_content.strip(),
                                "metadata": {
                                    "block_index": start_i,
                                    "char_count": len(chunk_content.strip())
                                }
                            })

        logfire.info(f"✅ Generated {len(chunks)} hierarchical chunks")
        return chunks
