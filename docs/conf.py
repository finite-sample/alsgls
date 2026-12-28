"""Sphinx configuration using the shared py-canon theme."""

from py_canon.sphinx import configure

configure(globals(), exclude_patterns=["_build", "Thumbs.db", ".DS_Store"])
myst_enable_extensions = [*globals()["myst_enable_extensions"], "dollarmath"]
