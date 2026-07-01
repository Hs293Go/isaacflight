"""Generate the API-reference pages from the ``isaacflight`` source tree.

Run by the ``mkdocs-gen-files`` plugin at build time: walk ``src/isaacflight`` and
emit one stub per public module (each an ``::: dotted.path`` directive), then
write a ``SUMMARY.md`` that ``mkdocs-literate-nav`` renders as the reference nav.
Nothing here imports the package -- paths are read off disk -- so the build stays
Isaac-free.
"""

from pathlib import Path

import mkdocs_gen_files

REFERENCE_DIR = "reference"
PACKAGE = "isaacflight"

nav = mkdocs_gen_files.Nav()
root = Path(__file__).parent.parent
src = root / "src"

for path in sorted((src / PACKAGE).rglob("*.py")):
    module_path = path.relative_to(src).with_suffix("")
    doc_path = path.relative_to(src).with_suffix(".md")
    full_doc_path = Path(REFERENCE_DIR, doc_path)

    parts = tuple(module_path.parts)

    if parts[-1] == "__init__":
        # Package __init__ becomes the section landing page (section-index plugin).
        parts = parts[:-1]
        doc_path = doc_path.with_name("index.md")
        full_doc_path = full_doc_path.with_name("index.md")
    elif parts[-1].startswith("_"):
        # Skip dunder entrypoints and private helpers (e.g. examples/_builders).
        continue

    if not parts:
        continue

    identifier = ".".join(parts)
    nav[parts] = doc_path.as_posix()

    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        fd.write(f"# `{identifier}`\n\n::: {identifier}\n")

    # "Edit on GitHub" points at the real source file, not the generated stub.
    mkdocs_gen_files.set_edit_path(full_doc_path, path.relative_to(root))

with mkdocs_gen_files.open(f"{REFERENCE_DIR}/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
