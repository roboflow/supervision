"""Regression tests for version-dependent output in the custom docs theme."""

import base64
import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

mike_mkdocs_utils = pytest.importorskip(
    "mike.mkdocs_utils",
    reason="docs theme rendering requires the docs dependency group",
)


def _render_docs_theme(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    github_stars: int | None = 49848,
    is_latest_release: bool = False,
    template_name: str = "main.html",
    page_url: str = "test/",
    page_title: str = "Test",
    page_meta: dict[str, Any] | None = None,
) -> str:
    """Render a theme template with the same config transformation Mike deploys.

    `page_title` is the nav label mkdocs sets as `page.title`, and `page_meta` the
    page's front matter. Static templates such as `404.html` get `page=None`, as mkdocs
    builds them.
    """
    if version:
        monkeypatch.setenv("MIKE_DOCS_VERSION", version)
    else:
        monkeypatch.delenv("MIKE_DOCS_VERSION", raising=False)
    if is_latest_release:
        monkeypatch.setenv("MIKE_IS_LATEST_RELEASE", "true")
    else:
        monkeypatch.delenv("MIKE_IS_LATEST_RELEASE", raising=False)

    config = mike_mkdocs_utils.load_config()
    config.extra["github_stars"] = github_stars
    template = config.theme.get_env().get_template(template_name)
    page = None
    if template_name not in config.theme.static_templates:
        page = SimpleNamespace(
            abs_url=f"{config.site_url}/{page_url}",
            canonical_url=f"{config.site_url}/{page_url}",
            content="",
            file=SimpleNamespace(),
            is_homepage=False,
            meta={} if page_meta is None else page_meta,
            nb_url=None,
            title=page_title,
            url=page_url,
        )
    nav = SimpleNamespace(homepage=SimpleNamespace(url=""))
    return str(
        template.render(
            base_url="",
            config=config,
            extra=config.extra,
            nav=nav,
            page=page,
        )
    )


def _json_ld_by_type(html: str) -> dict[str, dict[str, Any]]:
    """Parse rendered JSON-LD scripts and index them by schema type."""
    bodies = re.findall(
        r'<script type="application/ld\+json">\s*(.*?)\s*</script>',
        html,
        flags=re.DOTALL,
    )
    documents = [json.loads(body) for body in bodies]
    return {document["@type"]: document for document in documents}


@pytest.mark.parametrize(
    ("version", "is_latest_release", "expected_text"),
    [
        pytest.param("", False, None, id="plain-build"),
        pytest.param("latest", False, None, id="latest"),
        pytest.param(
            "develop",
            False,
            "You are reading the development version",
            id="development",
        ),
        pytest.param("0.30.0", False, "older version", id="historic"),
        pytest.param("0.30.2", True, None, id="current-release"),
    ],
)
def test_version_banner_matches_mike_version(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    is_latest_release: bool,
    expected_text: str | None,
) -> None:
    """Render warnings only for development and archived documentation.

    The `current-release` case guards the bug where a release's own docs tree
    warned its own readers away from itself: `mike deploy <tag>` always sets
    `doc_version` to the literal tag, never to `"latest"`, so without the
    `is_latest_release` override every numbered version — including the one
    `/latest/` currently serves — showed the archived-version banner.
    """
    html = _render_docs_theme(monkeypatch, version, is_latest_release=is_latest_release)

    if expected_text is None:
        assert "development version" not in html
        assert "older version" not in html
    else:
        assert expected_text in html
        assert (
            '<a href="https://supervision.roboflow.com/latest">'
            "<strong>latest stable release</strong></a>"
        ) in html
        other_text = "older version" if version == "develop" else "development version"
        assert other_text not in html


def _run_version_banner_layout_script(source: str) -> subprocess.CompletedProcess[str]:
    """Run the banner script against Material-style sidebar layout changes."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("version-banner layout test requires Node.js")

    harness = f"""
const source = {json.dumps(source)};
const mutationObservers = [];
const navigation = {{
  matches: true,
  listeners: [],
  addEventListener(_event, listener) {{ this.listeners.push(listener); }},
  dispatch() {{ this.listeners.forEach((listener) => listener()); }},
}};
const toc = {{
  matches: true,
  listeners: [],
  addEventListener(_event, listener) {{ this.listeners.push(listener); }},
  dispatch() {{ this.listeners.forEach((listener) => listener()); }},
}};
const makeSidebar = (type, top, height) => {{
  const scrollwrap = {{ style: {{ height }} }};
  return {{
    dataset: {{ mdType: type }},
    style: {{ top }},
    querySelector(selector) {{
      return selector === ".md-sidebar__scrollwrap" ? scrollwrap : null;
    }},
    scrollwrap,
  }};
}};
const navigationSidebar = makeSidebar("navigation", "48px", "600px");
const tocSidebar = makeSidebar("toc", "24px", "500px");
const banner = {{ hidden: false, offsetHeight: 32 }};
global.window = {{
  matchMedia: (query) => (query.includes("76.25") ? navigation : toc),
}};
global.document = {{
  documentElement: {{ style: {{ setProperty() {{}} }} }},
  querySelector: (selector) => (
    selector === "[data-md-component=outdated]" ? banner : null
  ),
  querySelectorAll: (selector) => (
    selector === "[data-md-component=sidebar]" ? [navigationSidebar, tocSidebar] : []
  ),
}};
global.ResizeObserver = class {{
  constructor(_callback) {{}}
  observe() {{}}
}};
global.MutationObserver = class {{
  constructor(callback) {{
    this.callback = callback;
    mutationObservers.push(this);
  }}
  observe() {{}}
}};

eval(source);
if (
  navigationSidebar.style.top !== "80px" ||
  navigationSidebar.scrollwrap.style.height !== "568px"
) {{
  throw new Error("navigation sidebar did not receive the banner adjustment");
}}
if (
  tocSidebar.style.top !== "56px" ||
  tocSidebar.scrollwrap.style.height !== "468px"
) {{
  throw new Error("toc sidebar did not receive the banner adjustment");
}}

navigationSidebar.style.top = "64px";
navigationSidebar.scrollwrap.style.height = "620px";
tocSidebar.style.top = "40px";
tocSidebar.scrollwrap.style.height = "520px";
mutationObservers.at(-1).callback();
if (
  navigationSidebar.style.top !== "96px" ||
  navigationSidebar.scrollwrap.style.height !== "588px"
) {{
  throw new Error("navigation Material relayout was not rebased");
}}
if (
  tocSidebar.style.top !== "72px" ||
  tocSidebar.scrollwrap.style.height !== "488px"
) {{
  throw new Error("toc Material relayout was not rebased");
}}

navigation.matches = false;
toc.matches = false;
navigation.dispatch();
toc.dispatch();
if (
  navigationSidebar.style.top !== "64px" ||
  navigationSidebar.scrollwrap.style.height !== "620px"
) {{
  throw new Error("navigation sidebar was not restored for mobile");
}}
if (
  tocSidebar.style.top !== "40px" ||
  tocSidebar.scrollwrap.style.height !== "520px"
) {{
  throw new Error("toc sidebar was not restored for mobile");
}}
"""
    return subprocess.run(
        [node, "--input-type=commonjs", "--eval", harness],
        capture_output=True,
        check=False,
        text=True,
    )


def test_version_banner_integrates_material_sidebar_layout() -> None:
    """Keep desktop sidebar offsets inline without shifting the mobile drawer."""
    repository_root = Path(__file__).parents[2]
    source = (repository_root / "docs/javascripts/version-banner.js").read_text()

    completed = _run_version_banner_layout_script(source)

    assert completed.returncode == 0, completed.stderr


def test_search_action_normalizes_mike_site_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the SearchAction path valid when Mike removes the trailing slash."""
    html = _render_docs_theme(monkeypatch, "develop")

    website = _json_ld_by_type(html)["WebSite"]
    assert website["potentialAction"]["target"] == (
        "https://supervision.roboflow.com/latest/search/?q={search_term_string}"
    )


@pytest.mark.parametrize(
    ("github_stars", "expected_count"),
    [
        pytest.param(49848, 49848, id="positive-count"),
        pytest.param(0, None, id="absent-count"),
    ],
)
def test_software_application_star_metadata(
    monkeypatch: pytest.MonkeyPatch,
    github_stars: int,
    expected_count: int | None,
) -> None:
    """Emit integer star metadata only when a positive count is configured."""
    html = _render_docs_theme(monkeypatch, "latest", github_stars)

    software = _json_ld_by_type(html)["SoftwareApplication"]
    if expected_count is None:
        assert "interactionStatistic" not in software
    else:
        interaction = software["interactionStatistic"]
        assert interaction["userInteractionCount"] == expected_count
        assert isinstance(interaction["userInteractionCount"], int)


@pytest.mark.parametrize(
    ("page_meta", "expected_title"),
    [
        pytest.param(
            {"title": "Track Objects on Video"},
            "Track Objects on Video",
            id="title-key-wins",
        ),
        pytest.param({}, "Track Objects", id="nav-label-fallback"),
    ],
)
def test_how_to_page_publishes_front_matter_title(
    monkeypatch: pytest.MonkeyPatch,
    page_meta: dict[str, Any],
    expected_title: str,
) -> None:
    """Publish the front matter `title:` over the nav label at every title site."""
    html = _render_docs_theme(
        monkeypatch,
        "latest",
        page_url="how_to/track_objects/",
        page_title="Track Objects",
        page_meta=page_meta,
    )

    documents = _json_ld_by_type(html)
    social_titles = re.findall(
        r'<meta (?:property="og|name="twitter):title" content="([^"]*)"', html
    )
    assert social_titles == [expected_title, expected_title]
    assert documents["TechArticle"]["name"] == expected_title
    assert documents["BreadcrumbList"]["itemListElement"][1]["name"] == expected_title
    question = documents["FAQPage"]["mainEntity"][0]["name"]
    assert question == f"How do I {expected_title.lower()} with supervision?"


def test_how_to_hub_skips_guide_schemas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the Learn hub out of the how-to TechArticle and FAQ schemas."""
    html = _render_docs_theme(
        monkeypatch,
        "latest",
        page_url="how_to/",
        page_title="Overview",
        page_meta={"title": "Learn"},
    )

    documents = _json_ld_by_type(html)
    assert "TechArticle" not in documents
    assert "FAQPage" not in documents
    assert documents["BreadcrumbList"]["itemListElement"][1]["name"] == "Learn"


def test_static_404_renders_without_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render `404.html`, which mkdocs builds with `page=None`, with fallback titles."""
    html = _render_docs_theme(monkeypatch, "latest", template_name="404.html")

    breadcrumb = _json_ld_by_type(html)["BreadcrumbList"]
    assert breadcrumb["itemListElement"][1]["name"] == "Supervision"


def test_cookbooks_page_loads_the_vendored_dompurify(
    monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """Load DOMPurify on the cookbooks page from the docs tree, not from a CDN."""
    html = _render_docs_theme(monkeypatch, "latest", template_name="cookbooks.html")

    sources = re.findall(r'<script src="([^"]*purify[^"]*)"', html)

    assert sources == ["../javascripts/vendor/purify.min.js"]
    vendored = repo_root / "docs" / "javascripts" / "vendor" / "purify.min.js"
    assert vendored.read_bytes().startswith(b"/*! @license DOMPurify ")


def test_vendored_dompurify_matches_its_pinned_integrity(
    repo_root: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """Fail when vendored DOMPurify differs from its pinned hash."""
    pinned = load_script("pin_cdn_scripts").DOMPURIFY_INTEGRITY
    vendored = repo_root / "docs" / "javascripts" / "vendor" / "purify.min.js"

    digest = base64.b64encode(hashlib.sha384(vendored.read_bytes()).digest()).decode()

    assert f"sha384-{digest}" == pinned
