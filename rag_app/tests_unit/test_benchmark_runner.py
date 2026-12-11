import json
from types import SimpleNamespace

from benchmark_runner import extract_pipeline_configs, extract_request_form, run_extract_cli


def test_extract_pipeline_matrix_contains_all_parser_format_pairs():
    configs = dict(extract_pipeline_configs())

    assert set(configs) == {
        "poc_cohere_extract_json",
        "poc_cohere_extract_toon",
        "poc_llamaparse_extract_json",
        "poc_llamaparse_extract_toon",
        "poc_docling_extract_json",
        "poc_docling_extract_toon",
    }
    assert configs["poc_docling_extract_toon"]["context_format"] == "toon"
    assert configs["poc_docling_extract_toon"]["schema_format"] == "json"


def test_extract_request_form_keeps_schema_json_and_selects_toon():
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    form = extract_request_form(
        {"parser_type": "docling", "context_format": "toon", "force_reparse": True},
        schema,
    )

    assert json.loads(form["schema"]) == schema
    assert form["parser"] == "docling"
    assert form["context_format"] == "toon"
    assert form["force_reparse"] == "true"


def test_extract_cli_uses_cross_version_supported_arguments():
    class FakeCLI:
        def run(self, **kwargs):
            return kwargs

    result = run_extract_cli(
        FakeCLI(),
        SimpleNamespace(
            pipeline="poc_docling_extract_toon",
            input_dir="input",
            output_dir="output",
            max_concurrent=1,
            force=True,
        ),
    )

    assert result["pipeline"] == "poc_docling_extract_toon"
    assert "per_file_timeout" not in result
