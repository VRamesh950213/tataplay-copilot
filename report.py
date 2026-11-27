"""Tiny helper that collects Markdown fragments; build_readme.py stitches them into README.md."""
import os
import numpy as np
import pandas as pd


def _fmt(v):
    """Format one cell for a Markdown table."""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.4f}"
    return str(v).replace("|", "/").replace("\n", " ")


def md_table(df, index=False):
    """Return a DataFrame as a Markdown table string."""
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(out)


class Report:
    """Collects headings, paragraphs and tables, then saves reports/<name>.md."""

    def __init__(self, name):
        self.name, self.lines = name, []

    def h(self, t):
        """Add a sub-heading."""
        self.lines += ["", f"### {t}", ""]

    def p(self, t):
        """Add a paragraph."""
        self.lines += [t, ""]

    def table(self, df, index=False):
        """Add a table."""
        self.lines += [md_table(df, index), ""]

    def kv(self, d):
        """Add a two-column metric/value table from a dict."""
        self.table(pd.DataFrame({"item": list(d.keys()), "value": list(d.values())}))

    def save(self):
        """Write the fragment to disk."""
        os.makedirs("reports", exist_ok=True)
        with open(f"reports/{self.name}.md", "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")