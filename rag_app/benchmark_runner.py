import argparse
import sys
import os
from pathlib import Path
import json

# Add paths to our external clones so we can import their modules if run with system python,
# or if run with their respective .venvs, this just ensures they're available.
WORKSPACE_ROOT = Path(__file__).parent.parent
PARSEBENCH_DIR = WORKSPACE_ROOT / "ParseBench"
EXTRACTBENCH_DIR = WORKSPACE_ROOT / "ExtractBench"
EXTRACTION_API_URL = os.getenv("POC_EXTRACTION_API_URL", "http://localhost:8000/api/extract")
EXTRACTION_PARSERS = ("cohere", "llamaparse", "docling")
EXTRACTION_CONTEXT_FORMATS = ("json", "toon")

sys.path.insert(0, str(PARSEBENCH_DIR / "src"))
sys.path.insert(0, str(EXTRACTBENCH_DIR / "src"))


def extract_pipeline_configs(force_reparse=False):
    """Return the six parser/format combinations used by ExtractBench."""
    return [
        (
            f"poc_{parser_type}_extract_{context_format}",
            {
                "schema_format": "json",
                "parser_type": parser_type,
                "context_format": context_format,
                "force_reparse": bool(force_reparse),
            },
        )
        for parser_type in EXTRACTION_PARSERS
        for context_format in EXTRACTION_CONTEXT_FORMATS
    ]


def extract_pipeline_configs(force_reparse=False):
    """Return the six parser/format combinations used by ExtractBench."""
    return [
        (
            f"poc_{parser_type}_extract_{context_format}",
            {
                "schema_format": "json",
                "parser_type": parser_type,
                "context_format": context_format,
                "force_reparse": bool(force_reparse),
            },
        )
        for parser_type in EXTRACTION_PARSERS
        for context_format in EXTRACTION_CONTEXT_FORMATS
    ]


def extract_request_form(config, schema):
    """Build the multipart fields sent to the extraction API."""
    return {
        "schema": json.dumps(schema, ensure_ascii=False),
        "parser": config.get("parser_type", "cohere"),
        "context_format": config.get("context_format", "json"),
        "force_reparse": str(bool(config.get("force_reparse", False))).lower(),
    }


def run_extract_cli(cli, args):
    """Invoke ExtractBench using arguments supported across current releases."""
    options = {}
    if getattr(args, "test", False):
        options["test"] = True
    return cli.run(
        pipeline=args.pipeline,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_concurrent=args.max_concurrent,
        force=args.force,
        **options,
    )

def run_parsebench(args):
    import httpx

    # We must import parse_bench here so it uses the ParseBench .venv
    from parse_bench.cli import BenchCLI
    from parse_bench.inference.providers.base import Provider, ProviderPermanentError
    from parse_bench.schemas.pipeline import PipelineSpec
    from parse_bench.schemas.product import ProductType
    from parse_bench.inference.providers.registry import register_provider
    from parse_bench.inference.pipelines import register_pipeline
    from parse_bench.schemas.pipeline_io import RawInferenceResult, InferenceResult, InferenceRequest
    from parse_bench.schemas.parse_output import (
        ParseOutput,
        PageIR,
        ParseLayoutPageIR,
        LayoutItemIR,
        LayoutSegmentIR,
    )
    from parse_bench.evaluation.layout_adapters.registry import register_layout_adapter
    from parse_bench.evaluation.layout_adapters.adapters import DoclingParseLayoutAdapter
    import datetime

    def _convert_md_tables_to_html(content: str) -> str:
        """Convert markdown pipe tables to HTML <table> so GriTS/TEDS can score them."""
        import markdown2

        def _flush(table_lines: list[str], out: list[str]) -> None:
            if len(table_lines) >= 2:
                html = markdown2.markdown("\n".join(table_lines), extras=["tables"]).strip()
                if "<table>" in html.lower():
                    out.append(html)
                    return
            out.extend(table_lines)

        result_parts: list[str] = []
        table_lines: list[str] = []
        in_table = False

        for line in content.split("\n"):
            if "|" in line and line.strip().startswith("|"):
                table_lines.append(line)
                in_table = True
                continue
            if in_table:
                _flush(table_lines, result_parts)
                table_lines = []
                in_table = False
            result_parts.append(line)

        if in_table:
            _flush(table_lines, result_parts)

        return "\n".join(result_parts)

    @register_provider("poc_http_parse")
    class POCHttpParseProvider(Provider):
        """Custom provider that hits our local RAG App parsing API."""
        def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
            file_path = Path(request.source_file_path)
            if file_path.suffix.lower() != ".pdf":
                raise ProviderPermanentError("The POC parsing API accepts PDF inputs only")
            
            parser_type = pipeline.config.get("parser_type", "cohere")
            
            started_at = datetime.datetime.now(datetime.timezone.utc)
            try:
                with file_path.open("rb") as f:
                    response = httpx.post(
                        "http://localhost:8000/api/parse",
                        files={"file": (file_path.name, f, "application/pdf")},
                        data={"parser": parser_type, "force_reparse": "true"},
                        timeout=600.0
                    )
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                raise ProviderPermanentError(f"API Error: {str(e)}")
            completed_at = datetime.datetime.now(datetime.timezone.utc)
            
            return RawInferenceResult(
                request=request,
                pipeline=pipeline,
                pipeline_name=pipeline.pipeline_name,
                product_type=pipeline.product_type,
                raw_output=data,
                started_at=started_at,
                completed_at=completed_at,
                latency_in_ms=int((completed_at - started_at).total_seconds() * 1000)
            )

        def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
            data = raw_result.raw_output
            raw_markdown = data.get("markdown") or data.get("data") or ""
            markdown = _convert_md_tables_to_html(raw_markdown)
            
            raw_pages = data.get("pages") or []
            blocks = data.get("blocks") or []
            
            # Construct pages: list[PageIR]
            pages: list[PageIR] = []
            for page_info in raw_pages:
                p_num = page_info.get("page", 1)
                page_idx = p_num - 1 if p_num > 0 else 0
                page_md = _convert_md_tables_to_html(page_info.get("markdown", ""))
                pages.append(PageIR(page_index=page_idx, markdown=page_md))
            pages.sort(key=lambda p: p.page_index)
            
            # Fallback if raw_pages was empty
            if not pages and blocks:
                page_dict: dict[int, list[str]] = {}
                for b in blocks:
                    p = b.get("page_number", 1)
                    page_dict.setdefault(p, []).append(b.get("content", ""))
                for p_num, texts in sorted(page_dict.items()):
                    page_idx = p_num - 1 if p_num > 0 else 0
                    pages.append(PageIR(page_index=page_idx, markdown=_convert_md_tables_to_html("\n\n".join(texts))))
            
            if pages and not markdown:
                markdown = "\n\n".join(p.markdown for p in pages)
                
            # Construct layout_pages: list[ParseLayoutPageIR]
            layout_pages: list[ParseLayoutPageIR] = []
            if blocks:
                blocks_by_page: dict[int, list[dict]] = {}
                for b in blocks:
                    p_num = b.get("page_number", 1)
                    blocks_by_page.setdefault(p_num, []).append(b)
                
                for p_num, page_blks in sorted(blocks_by_page.items()):
                    items: list[LayoutItemIR] = []
                    page_w = 612.0
                    page_h = 792.0
                    DOCLING_LABEL_TO_CANONICAL = {
                        "page_header": "Page-header",
                        "header": "Page-header",
                        "page_footer": "Page-footer",
                        "footer": "Page-footer",
                        "section_header": "Section-header",
                        "subtitle": "Section-header",
                        "title": "Title",
                        "caption": "Caption",
                        "footnote": "Footnote",
                        "formula": "Formula",
                        "list_item": "List-item",
                        "code": "Code",
                        "picture": "Picture",
                        "image": "Picture",
                        "figure": "Picture",
                        "chart": "Picture",
                        "table": "Table",
                        "text": "Text",
                        "paragraph": "Text",
                    }

                    header_texts = []
                    footer_texts = []
                    for b in page_blks:
                        b_type = b.get("type", "text")
                        raw_label = str(b.get("label") or b_type).lower()
                        bbox = b.get("bbox")
                        content = b.get("content", "")
                        if b.get("page_width"):
                            page_w = float(b["page_width"])
                        if b.get("page_height"):
                            page_h = float(b["page_height"])

                        if raw_label in ("page_header", "header"):
                            header_texts.append(content)
                        elif raw_label in ("page_footer", "footer"):
                            footer_texts.append(content)

                        canonical_type = DOCLING_LABEL_TO_CANONICAL.get(raw_label)
                        if not canonical_type:
                            canonical_type = "Table" if b_type == "table" else ("Picture" if b_type in ("picture", "chart") else "Text")

                        seg = None
                        if bbox and len(bbox) == 4:
                            seg = LayoutSegmentIR(
                                x=bbox[0],
                                y=bbox[1],
                                w=bbox[2],
                                h=bbox[3],
                                confidence=1.0,
                                label=canonical_type,
                            )

                        items.append(
                            LayoutItemIR(
                                type=canonical_type,
                                score=1.0,
                                value=content,
                                md=content,
                                html=b.get("html") or (content if b_type == "table" and "<table" in content.lower() else ""),
                                bbox=seg,
                                layout_segments=[seg] if seg else [],
                            )
                        )

                    page_md = ""
                    for p in pages:
                        if p.page_index == (p_num - 1):
                            page_md = p.markdown
                            break

                    layout_pages.append(
                        ParseLayoutPageIR(
                            page_number=p_num,
                            width=page_w,
                            height=page_h,
                            md=page_md,
                            items=items,
                            page_header_markdown="\n".join(header_texts) if header_texts else "",
                            page_footer_markdown="\n".join(footer_texts) if footer_texts else "",
                        )
                    )

            output = ParseOutput(
                task_type="parse",
                example_id=raw_result.request.example_id,
                pipeline_name=raw_result.pipeline_name,
                pages=pages,
                layout_pages=layout_pages,
                markdown=markdown,
            )
            return InferenceResult(
                request=raw_result.request,
                pipeline_name=raw_result.pipeline_name,
                product_type=raw_result.product_type,
                raw_output=raw_result.raw_output,
                output=output,
                started_at=raw_result.started_at,
                completed_at=raw_result.completed_at,
                latency_in_ms=raw_result.latency_in_ms,
            )
    
    for p_type in ["cohere", "llamaparse", "docling"]:
        spec = PipelineSpec(
            pipeline_name=f"poc_{p_type}_parse",
            provider_name="poc_http_parse",
            product_type=ProductType.PARSE,
            config={"parser_type": p_type}
        )
        register_pipeline(spec)

    print(f"Starting ParseBench on {args.input_dir} using pipeline {args.pipeline}...")
    cli = BenchCLI()
    sys.exit(cli.run(
        pipeline=args.pipeline,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_concurrent=args.max_concurrent,
        group=getattr(args, "group", None),
        force=args.force
    ))

def run_extractbench(args):
    import httpx

    try:
        from extract_bench.cli import BenchCLI
        from extract_bench.inference.providers.base import Provider, ProviderPermanentError
        from extract_bench.schemas.pipeline import PipelineSpec
        from extract_bench.schemas.product import ProductType
        from extract_bench.inference.providers.registry import register_provider
        from extract_bench.inference.pipelines import register_pipeline
        from extract_bench.schemas.pipeline_io import RawInferenceResult, InferenceResult, InferenceRequest
        from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
        import datetime
    except ImportError:
        print("Failed to import extract_bench. Make sure to run this script using ../ExtractBench/.venv/bin/python")
        sys.exit(1)

    @register_provider("poc_http_extract")
    class POCHttpExtractProvider(Provider):
        def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
            file_path = Path(request.source_file_path)
            if file_path.suffix.lower() != ".pdf":
                raise ProviderPermanentError("The POC extraction API accepts PDF inputs only")
            
            schema = request.schema_override or pipeline.config.get("schema")
            if not schema:
                raise ProviderPermanentError("Schema is required for extraction")
                
            parser_type = pipeline.config.get("parser_type", "cohere")
            context_format = pipeline.config.get("context_format", "json")
            if parser_type not in EXTRACTION_PARSERS:
                raise ProviderPermanentError(f"Unsupported parser: {parser_type}")
            if context_format not in EXTRACTION_CONTEXT_FORMATS:
                raise ProviderPermanentError(f"Unsupported context format: {context_format}")
                
            started_at = datetime.datetime.now(datetime.timezone.utc)
            try:
                with file_path.open("rb") as f:
                    response = httpx.post(
                        EXTRACTION_API_URL,
                        files={"file": (file_path.name, f, "application/pdf")},
                        data=extract_request_form(pipeline.config, schema),
                        timeout=1800.0
                    )
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                raise ProviderPermanentError(f"API Error: {str(e)}")
            if data.get("status") != "success" or not isinstance(data.get("data"), (dict, list)):
                raise ProviderPermanentError("Extraction API returned empty or invalid data")

            # ExtractBench reads usage figures from top-level raw-output keys.
            # Preserve the complete backend response and promote authoritative metrics.
            metrics = data.get("metrics")
            if isinstance(metrics, dict):
                for key in ("input_tokens", "output_tokens"):
                    value = metrics.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        data[key] = value
                if isinstance(metrics.get("pages"), (int, float)):
                    data["num_pages"] = metrics["pages"]
                if "input_tokens" in data and "output_tokens" in data:
                    data["total_tokens"] = data["input_tokens"] + data["output_tokens"]

            completed_at = datetime.datetime.now(datetime.timezone.utc)
            
            return RawInferenceResult(
                request=request,
                pipeline=pipeline,
                pipeline_name=pipeline.pipeline_name,
                product_type=pipeline.product_type,
                raw_output=data,
                started_at=started_at,
                completed_at=completed_at,
                latency_in_ms=int((completed_at - started_at).total_seconds() * 1000)
            )

        def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
            raw_citations = raw_result.raw_output.get("field_citations") or []
            field_citations = []
            for citation in raw_citations:
                if not isinstance(citation, dict) or not citation.get("field_path"):
                    continue
                try:
                    page = max(1, int(citation.get("page", 1)))
                except (TypeError, ValueError):
                    page = 1
                bbox = citation.get("bbox")
                if not (
                    isinstance(bbox, list)
                    and len(bbox) == 4
                    and all(isinstance(value, (int, float)) for value in bbox)
                ):
                    bbox = None
                field_citations.append(
                    FieldCitation(
                        field_path=str(citation["field_path"]),
                        page=page,
                        bbox=bbox,
                        source="poc_extraction_api",
                        metadata={
                            "block_id": citation.get("block_id"),
                            "bbox_level": citation.get("bbox_level", "unavailable"),
                            "evidence_text": citation.get("evidence_text"),
                            "evidence_verification": citation.get("evidence_verification"),
                        },
                    )
                )
            output = ExtractOutput(
                example_id=raw_result.request.example_id,
                pipeline_name=raw_result.pipeline_name,
                extracted_data=raw_result.raw_output.get("data", {}),
                field_citations=field_citations,
            )
            return InferenceResult(
                request=raw_result.request,
                pipeline_name=raw_result.pipeline_name,
                product_type=raw_result.product_type,
                raw_output=raw_result.raw_output,
                output=output,
                started_at=raw_result.started_at,
                completed_at=raw_result.completed_at,
                latency_in_ms=raw_result.latency_in_ms,
            )
    
    for pipeline_name, config in extract_pipeline_configs(args.force_reparse):
        spec = PipelineSpec(
            pipeline_name=pipeline_name,
            provider_name="poc_http_extract",
            product_type=ProductType.EXTRACT,
            config=config,
            per_file_timeout=1800.0,
        )
        register_pipeline(spec)

    print(f"Starting ExtractBench on {args.input_dir} using pipeline {args.pipeline}...")
    cli = BenchCLI()
    sys.exit(run_extract_cli(cli, args))

def main():
    parser = argparse.ArgumentParser(description="RAG App Benchmark Runner")
    subparsers = parser.add_subparsers(dest="benchmark", required=True)
    
    # ParseBench Parser
    parse_parser = subparsers.add_parser("parse", help="Run ParseBench")
    parse_parser.add_argument("--pipeline", type=str, default="poc_cohere_parse")
    parse_parser.add_argument("--input-dir", type=Path, default=Path("data/parse_test"))
    parse_parser.add_argument("--output-dir", type=Path, default=Path("benchmarks_output/parse"))
    parse_parser.add_argument("--group", type=str, default=None)
    parse_parser.add_argument("--max-concurrent", type=int, default=1)
    parse_parser.add_argument("--force", action="store_true")
    
    # ExtractBench Parser
    extract_parser = subparsers.add_parser("extract", help="Run ExtractBench")
    extract_parser.add_argument("--pipeline", type=str, default="poc_cohere_extract_json")
    extract_parser.add_argument("--input-dir", type=Path, default=None)
    extract_parser.add_argument("--output-dir", type=Path, default=Path("benchmarks_output/extract"))
    extract_parser.add_argument("--max-concurrent", type=int, default=1)
    extract_parser.add_argument("--force", action="store_true")
    extract_parser.add_argument("--test", action="store_true", help="Run on a small test dataset")
    extract_parser.add_argument(
        "--force-reparse",
        action="store_true",
        help="Bypass the backend parser cache; --force alone only reruns ExtractBench",
    )
    
    args = parser.parse_args()
    
    if args.benchmark == "parse":
        run_parsebench(args)
    elif args.benchmark == "extract":
        run_extractbench(args)

if __name__ == "__main__":
    main()
