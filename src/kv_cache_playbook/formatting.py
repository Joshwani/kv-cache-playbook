"""Small formatting helpers with no third-party dependency."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def format_table(rows: Iterable[Mapping[str, object]], columns: list[str] | None = None) -> str:
    """Format dictionaries as a GitHub-flavored Markdown table."""

    row_list = list(rows)
    if not row_list:
        return "(no rows)"
    if columns is None:
        columns = list(row_list[0].keys())
    rendered = [{column: str(row.get(column, "")) for column in columns} for row in row_list]
    widths = {
        column: max(len(column), *(len(row[column]) for row in rendered)) for column in columns
    }
    header = "| " + " | ".join(column.ljust(widths[column]) for column in columns) + " |"
    divider = "| " + " | ".join("-" * widths[column] for column in columns) + " |"
    body = [
        "| " + " | ".join(row[column].ljust(widths[column]) for column in columns) + " |"
        for row in rendered
    ]
    return "\n".join([header, divider, *body])


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"
