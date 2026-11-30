import re
from typing import Any, Dict, List, Set

import tree_sitter_python as tspython
from tree_sitter import Language, Parser, Node

PY_LANGUAGE = Language(tspython.language())
parser = Parser(PY_LANGUAGE)


def parse_diff_modified_lines(patch: str) -> Set[int]:
    """
    Parses a unified git diff patch and returns the set of 1-indexed line numbers
    in the new file that were added or modified.
    """
    modified_lines: Set[int] = set()
    if not patch:
        return modified_lines

    current_new_line = 0
    for line in patch.splitlines():
        if line.startswith("@@"):
            match = re.search(r"\+(\d+)(?:,(\d+))?", line)
            if match:
                current_new_line = int(match.group(1))
            continue

        if current_new_line <= 0:
            continue

        if line.startswith("+") and not line.startswith("+++"):
            modified_lines.add(current_new_line)
            current_new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            # Deletion anchors the surrounding line in the new file
            modified_lines.add(current_new_line)
        else:
            current_new_line += 1

    return modified_lines


def extract_imports(source_code: str) -> List[str]:
    """Extracts top-level Python import statements using Tree-sitter."""
    tree = parser.parse(bytes(source_code, "utf-8"))
    imports: List[str] = []
    for child in tree.root_node.children:
        if child.type in ("import_statement", "import_from_statement"):
            imports.append(child.text.decode("utf-8"))
    return imports


def extracted_modified_entities(
    source_code: str,
    modified_lines: set[int]
):
    tree = parser.parse(bytes(source_code, "utf-8"))
    extracted_entities = []

    def visitor(node: Node):
        if node.type == "function_definition":
            start_line = node.start_point.row + 1
            end_line = node.end_point.row + 1

            if any(
                line in modified_lines
                for line in range(start_line, end_line + 1)
            ):
                extracted_entities.append({
                    "name": (
                        node.child_by_field_name("name").text.decode("utf-8")
                        if node.child_by_field_name("name")
                        else "anonymous"
                    ),
                    "type": node.type,
                    "code_snippet": node.text.decode("utf-8"),
                    "start_line": start_line,
                    "end_line": end_line
                })
                return

        elif node.type == "class_definition":
            start_line = node.start_point.row + 1
            end_line = node.end_point.row + 1

            if any(
                line in modified_lines
                for line in range(start_line, end_line + 1)
            ):
                # First visit children so specific modified methods get extracted
                count_before = len(extracted_entities)
                for child in node.children:
                    visitor(child)
                # If no child method matched, the modification was at class-level
                if len(extracted_entities) == count_before:
                    extracted_entities.append({
                        "name": (
                            node.child_by_field_name("name").text.decode("utf-8")
                            if node.child_by_field_name("name")
                            else "anonymous"
                        ),
                        "type": node.type,
                        "code_snippet": node.text.decode("utf-8"),
                        "start_line": start_line,
                        "end_line": end_line
                    })
                return

        for child in node.children:
            visitor(child)

    visitor(tree.root_node)

    return extracted_entities


def prune_pr_files(pr_files: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Runs Tree-sitter AST pruning across all modified Python files in a PR.
    Returns pruned file summaries, a compact LLM prompt context, and exact
    character/token reduction metrics.
    """
    pruned_files: List[Dict[str, Any]] = []
    prompt_sections: List[str] = []
    original_chars = 0
    pruned_chars = 0

    for file_info in pr_files:
        path = file_info.get("path", "")
        diff = file_info.get("diff", "")
        source_code = file_info.get("source_code", "")

        if not path.endswith(".py") or not source_code:
            continue

        original_chars += len(source_code)
        modified_lines = parse_diff_modified_lines(diff)
        imports = extract_imports(source_code)
        entities = extracted_modified_entities(source_code, modified_lines) if modified_lines else []

        if entities:
            entity_blocks = "\n\n".join(
                f"# {e['type']}: {e['name']} (lines {e['start_line']}-{e['end_line']})\n{e['code_snippet']}"
                for e in entities
            )
            imports_block = "\n".join(imports)
            pruned_code = f"{imports_block}\n\n{entity_blocks}".strip() if imports_block else entity_blocks
        else:
            # Fallback to diff if modifications were purely top-level statements
            pruned_code = diff or source_code[:2000]

        pruned_chars += len(pruned_code)
        pruned_files.append({
            "path": path,
            "diff": diff,
            "modified_lines": sorted(modified_lines),
            "extracted_ast_context": entities,
            "pruned_code": pruned_code,
        })
        prompt_sections.append(
            f"### File: `{path}`\n```python\n{pruned_code}\n```"
        )

    reduction_pct = (
        round((1.0 - (pruned_chars / original_chars)) * 100.0, 1)
        if original_chars > 0 and pruned_chars <= original_chars
        else 0.0
    )

    return {
        "modified_files": pruned_files,
        "pruned_context": "\n\n".join(prompt_sections),
        "metrics": {
            "files_analyzed": len(pruned_files),
            "original_chars": original_chars,
            "pruned_chars": pruned_chars,
            "reduction_pct": reduction_pct,
        },
    }