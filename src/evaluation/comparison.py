"""Generate comparison tables across model variants."""

import csv
from pathlib import Path

from loguru import logger


def generate_comparison_table(
    results_file: str,
    output_file: str | None = None,
) -> str:
    """Generate a formatted comparison table from benchmark results.

    Args:
        results_file: Path to CSV with benchmark results.
        output_file: Optional path to save the formatted table.

    Returns:
        Formatted table string.
    """
    results_path = Path(results_file)
    if not results_path.exists():
        logger.warning(f"Results file not found: {results_file}")
        return "No results available."

    with open(results_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return "No results available."

    # Build table
    headers = list(rows[0].keys())
    col_widths = [max(len(h), max(len(str(row.get(h, ""))) for row in rows)) for h in headers]

    lines = []
    # Header
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    lines.append(header_line)
    lines.append("-|-".join("-" * w for w in col_widths))

    # Data rows
    for row in rows:
        data_line = " | ".join(str(row.get(h, "")).ljust(w) for h, w in zip(headers, col_widths))
        lines.append(data_line)

    table = "\n".join(lines)

    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            f.write(table)
        logger.info(f"Comparison table saved to {output_file}")

    return table
