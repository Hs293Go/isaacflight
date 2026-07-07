"""mkdocs hook: make the inlined README's repo-relative links work on the site.

The landing page (docs/index.md) inlines README.md verbatim via pymdownx.snippets
(single source of truth). On GitHub the README links repo-relative
(``docs/media/...``, ``docs/benchmarks.md``); on the built site the page lives at
the site root, where ``docs/`` is the root itself. The snippet expands DURING
markdown conversion (after ``on_page_markdown``), so the rewrite happens on the
rendered HTML: ``docs/<page>.md`` becomes the pretty URL ``<page>/`` and
``docs/media/...`` drops the prefix. The ``getting-started/`` trees are standalone
repo projects, not site pages, so those links stay repo-relative and only resolve
on GitHub.

(mkdocs' link validation runs at the markdown stage and still warns about the
``docs/...`` targets on index.md; those warnings are expected -- the shipped HTML
is rewritten here.)
"""

import re


def on_page_content(html, page, config, files):
    """Re-base the landing page's repo-relative README links to the site root."""
    _ = config, files
    if page.file.src_uri != "index.md":
        return html
    html = re.sub(r'(src|href)="docs/media/', r'\1="media/', html)
    return re.sub(r'href="docs/([\w./-]+)\.md"', r'href="\1/"', html)
