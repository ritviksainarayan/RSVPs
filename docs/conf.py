"""Sphinx configuration for the RSVPs documentation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsvps._version import __version__  # noqa: E402

project = "RSVPs"
author = "Ritvik Sai Narayan"
copyright = "2026, the RSVPs authors"
release = version = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

# Markdown pages (MyST)
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]

# API reference from the numpy-style docstrings. The fitting stack is mocked
# (only rsvps.fitting imports it at module level; everything optional is
# imported inside functions), so the docs build needs only numpy, scipy,
# pandas and astropy.
autodoc_mock_imports = ["jax", "harv", "numpyro", "equinox", "unxt"]
autodoc_typehints = "none"
autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}

html_theme = "furo"
html_title = "RSVPs"
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
