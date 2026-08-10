"""analyzer.py - Data analysis and visualization for query results.

Provides statistical analysis, trend detection, outlier detection,
and chart generation capabilities for the NL2SQL Agent.
"""
import json
import logging
import os
import math
from collections import Counter

logger = logging.getLogger(__name__)

# Try importing matplotlib; gracefully degrade if not available
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False
    logger.warning("matplotlib not available, chart generation disabled")


# Try to find a Chinese font
def _find_cjk_font():
    """Find a CJK-capable font on the system."""
    if not _MPL_AVAILABLE:
        return None
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun", "KaiTi",
        "Noto Sans CJK SC", "WenQuanYi Micro Hei",
        "Arial Unicode MS", "Malgun Gothic",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    # Fallback: try any font with "CJK" or "Hei" or "YaHei" in name
    for f in fm.fontManager.ttflist:
        fn = f.name.lower()
        if any(kw in fn for kw in ("hei", "yahei", "cjk", "ming", "song")):
            return f.name
    return None


_CJK_FONT = None


def _get_cjk_font():
    global _CJK_FONT
    if _CJK_FONT is None:
        _CJK_FONT = _find_cjk_font()
    return _CJK_FONT


def _configure_matplotlib():
    """Configure matplotlib for CJK rendering."""
    if not _MPL_AVAILABLE:
        return
    font = _get_cjk_font()
    if font:
        plt.rcParams["font.family"] = font
        plt.rcParams["axes.unicode_minus"] = False
    else:
        logger.warning("No CJK font found, chart labels may not render correctly")


_configure_matplotlib()


# =============================================================================
# Analysis Functions
# =============================================================================

def analyze_data(columns, rows):
    """Perform statistical analysis on query result data.

    Args:
        columns: list of column names
        rows: list of row tuples/lists

    Returns:
        dict with analysis results
    """
    if not rows or not columns:
        return {"error": "No data to analyze", "summary": "empty dataset"}

    col_count = len(columns)
    row_count = len(rows)

    # Determine column types
    col_types = _infer_column_types(columns, rows)

    result = {
        "row_count": row_count,
        "column_count": col_count,
        "columns": columns,
        "numeric_analysis": {},
        "categorical_analysis": {},
        "trends": [],
        "outliers": [],
        "correlations": [],
        "summary": "",
    }

    # Analyze numeric columns
    numeric_cols = [i for i, t in enumerate(col_types) if t == "numeric"]
    if numeric_cols:
        for i in numeric_cols:
            col_name = columns[i]
            values = [_safe_float(rows[r][i]) for r in range(row_count)]
            values = [v for v in values if v is not None]
            if len(values) < 2:
                continue
            values.sort()
            n = len(values)
            mean_val = sum(values) / n
            median_val = values[n // 2] if n % 2 == 1 else (values[n // 2 - 1] + values[n // 2]) / 2
            variance = sum((v - mean_val) ** 2 for v in values) / n
            std_val = math.sqrt(variance)

            result["numeric_analysis"][col_name] = {
                "count": n,
                "min": values[0],
                "max": values[-1],
                "mean": round(mean_val, 2),
                "median": round(median_val, 2),
                "std": round(std_val, 2),
                "q1": _percentile(values, 25),
                "q3": _percentile(values, 75),
                "sum": round(sum(values), 2),
            }

            # Outlier detection (IQR method)
            q1 = _percentile(values, 25)
            q3 = _percentile(values, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_indices = [r for r in range(row_count)
                               if _safe_float(rows[r][i]) is not None
                               and (_safe_float(rows[r][i]) < lower or _safe_float(rows[r][i]) > upper)]
            if outlier_indices:
                result["outliers"].append({
                    "column": col_name,
                    "count": len(outlier_indices),
                    "threshold_low": round(lower, 2),
                    "threshold_high": round(upper, 2),
                    "sample_indices": outlier_indices[:5],
                })

            # Trend detection (if column name suggests time)
            if _is_time_column(col_name):
                trend = _detect_trend(values)
                if trend:
                    result["trends"].append({
                        "column": col_name,
                        "direction": trend["direction"],
                        "change_pct": trend["change_pct"],
                        "description": trend["description"],
                    })

    # Analyze categorical columns
    cat_cols = [i for i, t in enumerate(col_types) if t == "categorical"]
    for i in cat_cols:
        col_name = columns[i]
        values = [str(rows[r][i]) if rows[r][i] is not None else "(null)"
                  for r in range(row_count)]
        counter = Counter(values)
        top_n = counter.most_common(5)
        null_count = counter.get("(null)", 0)

        result["categorical_analysis"][col_name] = {
            "unique_count": len(counter),
            "total_count": row_count,
            "null_count": null_count,
            "top_values": [{"value": v, "count": c} for v, c in top_n],
        }

        # Warn if too many unique values (likely not useful for grouping)
        if len(counter) > row_count * 0.5 and len(counter) > 10:
            result["categorical_analysis"][col_name]["warning"] = (
                f"High cardinality: {len(counter)} unique values in {row_count} rows"
            )

    # Correlation between numeric columns
    if len(numeric_cols) >= 2:
        for a_idx in range(len(numeric_cols)):
            for b_idx in range(a_idx + 1, len(numeric_cols)):
                col_a = numeric_cols[a_idx]
                col_b = numeric_cols[b_idx]
                a_vals = [_safe_float(rows[r][col_a]) for r in range(row_count)]
                b_vals = [_safe_float(rows[r][col_b]) for r in range(row_count)]
                pairs = [(a, b) for a, b in zip(a_vals, b_vals)
                         if a is not None and b is not None]
                if len(pairs) >= 3:
                    corr = _pearson_correlation(
                        [p[0] for p in pairs], [p[1] for p in pairs])
                    if abs(corr) > 0.3:
                        result["correlations"].append({
                            "col_a": columns[col_a],
                            "col_b": columns[col_b],
                            "correlation": round(corr, 3),
                            "strength": "strong" if abs(corr) > 0.7 else "moderate",
                        })

    # Generate summary
    result["summary"] = _generate_summary(result, columns, rows)

    return result


def generate_chart(columns, rows, chart_type="bar", title="",
                   x_col=None, y_col=None, output_dir=None):
    """Generate a chart image from query result data.

    Args:
        columns: list of column names
        rows: list of row tuples/lists
        chart_type: "bar", "line", "pie", or "scatter"
        title: chart title (optional)
        x_col: column name for x-axis (auto-detected if None)
        y_col: column name for y-axis (auto-detected if None)
        output_dir: directory to save chart image (uses temp dir if None)

    Returns:
        dict with "success", "image_path", and "chart_type"
    """
    if not _MPL_AVAILABLE:
        return {
            "success": False,
            "error": "matplotlib is not installed. Run: pip install matplotlib",
        }

    if not rows or not columns:
        return {"success": False, "error": "No data to chart"}

    col_types = _infer_column_types(columns, rows)

    # Auto-detect columns
    if x_col is None:
        # First categorical or first column
        for i, t in enumerate(col_types):
            if t == "categorical":
                x_col = columns[i]
                break
        if x_col is None:
            x_col = columns[0]

    if y_col is None:
        # First numeric column
        for i, t in enumerate(col_types):
            if t == "numeric" and columns[i] != x_col:
                y_col = columns[i]
                break
        if y_col is None:
            y_col = columns[-1]

    # Extract data
    x_idx = columns.index(x_col) if x_col in columns else 0
    y_idx = columns.index(y_col) if y_col in columns else (1 if len(columns) > 1 else 0)

    x_labels = [str(rows[r][x_idx]) if rows[r][x_idx] is not None else ""
                for r in range(min(len(rows), 50))]
    y_values = [_safe_float(rows[r][y_idx]) or 0
                for r in range(min(len(rows), 50))]

    if len(rows) > 50:
        x_labels.append(f"...({len(rows) - 50} more)")
        y_values.append(0)

    # Truncate long labels
    x_labels = [lbl[:20] + "..." if len(lbl) > 20 else lbl for lbl in x_labels]

    # Create chart
    fig, ax = plt.subplots(figsize=(10, 5))
    if not title:
        title = f"{y_col} by {x_col}"

    try:
        if chart_type == "bar":
            colors = plt.cm.Blues([0.3 + i * 0.5 / max(len(y_values), 1) for i in range(len(y_values))])
            ax.bar(range(len(x_labels)), y_values, color=colors, edgecolor="white")
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)

        elif chart_type == "line":
            ax.plot(range(len(y_values)), y_values, "o-", color="#2196F3",
                    linewidth=2, markersize=5)
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
            ax.fill_between(range(len(y_values)), y_values, alpha=0.1, color="#2196F3")

        elif chart_type == "pie":
            # Only show top 8 slices
            if len(y_values) > 8:
                others_idx = 8
                others_sum = sum(y_values[others_idx:])
                x_labels = x_labels[:8] + ["Others"]
                y_values = y_values[:8] + [others_sum]
            colors = plt.cm.Set3(range(len(y_values)))
            wedges, texts, autotexts = ax.pie(
                y_values, labels=x_labels, autopct="%1.1f%%",
                colors=colors, startangle=90)
            for t in autotexts:
                t.set_fontsize(8)

        elif chart_type == "scatter":
            ax.scatter(range(len(y_values)), y_values, c="#FF5722",
                       alpha=0.6, edgecolors="white", s=60)
            ax.set_xticks(range(len(x_labels))[::max(1, len(x_labels)//10)])
            ax.set_xticklabels(x_labels[::max(1, len(x_labels)//10)],
                               rotation=45, ha="right", fontsize=8)

        ax.set_title(title, fontsize=13, fontweight="bold")
        if chart_type != "pie":
            ax.set_ylabel(y_col)
            ax.set_xlabel(x_col)
            ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        # Save to file
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(__file__), "..", "charts")
        os.makedirs(output_dir, exist_ok=True)

        import time as _time
        filename = f"chart_{chart_type}_{int(_time.time())}.png"
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=120, bbox_inches="tight")
        plt.close(fig)

        return {
            "success": True,
            "image_path": os.path.abspath(filepath),
            "chart_type": chart_type,
            "title": title,
            "x_col": x_col,
            "y_col": y_col,
            "data_points": len(rows),
        }

    except Exception as e:
        plt.close(fig)
        logger.error("Chart generation failed: %s", e, exc_info=True)
        return {"success": False, "error": str(e)}


# =============================================================================
# Helper Functions
# =============================================================================

def _safe_float(val):
    """Safely convert a value to float, returning None on failure."""
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _infer_column_types(columns, rows):
    """Infer column types (numeric or categorical) from data."""
    types = []
    for i, col_name in enumerate(columns):
        sample = []
        for r in range(min(len(rows), 20)):
            v = rows[r][i]
            if v is not None:
                sample.append(v)
        if not sample:
            types.append("categorical")
            continue
        numeric_count = sum(1 for v in sample if _safe_float(v) is not None)
        if numeric_count >= len(sample) * 0.7:
            types.append("numeric")
        else:
            types.append("categorical")
    return types


def _percentile(sorted_values, p):
    """Calculate the p-th percentile from sorted values."""
    if not sorted_values:
        return 0
    n = len(sorted_values)
    k = (p / 100) * (n - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    d0 = sorted_values[f] * (c - k)
    d1 = sorted_values[c] * (k - f)
    return d0 + d1


def _is_time_column(col_name):
    """Check if column name suggests it contains time/date data."""
    time_keywords = ["date", "time", "year", "month", "day", "week",
                     "日期", "时间", "年", "月", "日", "周", "季度", "quarter"]
    lower = col_name.lower()
    return any(kw in lower for kw in time_keywords)


def _detect_trend(values):
    """Detect if a sorted series has an upward or downward trend."""
    if len(values) < 3:
        return None
    first_half = values[:len(values)//2]
    second_half = values[len(values)//2:]
    avg_first = sum(first_half) / len(first_half)
    avg_second = sum(second_half) / len(second_half)
    if avg_first == 0:
        return None
    change_pct = round((avg_second - avg_first) / abs(avg_first) * 100, 1)
    direction = "up" if change_pct > 0 else "down" if change_pct < 0 else "flat"
    if abs(change_pct) < 2:
        return None
    desc = (
        f"{'上升' if direction == 'up' else '下降'} {abs(change_pct)}%"
        if direction in ("up", "down")
        else "基本持平"
    )
    return {"direction": direction, "change_pct": change_pct, "description": desc}


def _pearson_correlation(x, y):
    """Calculate Pearson correlation coefficient."""
    n = len(x)
    if n < 3:
        return 0
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
    std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
    if std_x == 0 or std_y == 0:
        return 0
    return cov / (std_x * std_y)


def _generate_summary(analysis, columns, rows):
    """Generate a natural-language summary of the analysis."""
    parts = []

    if analysis["numeric_analysis"]:
        for col, stats in analysis["numeric_analysis"].items():
            parts.append(
                f"{col}: 共{stats['count']}条, "
                f"范围[{stats['min']}, {stats['max']}], "
                f"均值{stats['mean']}, 中位数{stats['median']}"
            )

    if analysis["trends"]:
        for trend in analysis["trends"]:
            parts.append(f"趋势: {trend['column']} {trend['description']}")

    if analysis["outliers"]:
        for out in analysis["outliers"]:
            parts.append(
                f"异常: {out['column']} 有 {out['count']} 个离群值 "
                f"(阈值: [{out['threshold_low']}, {out['threshold_high']}])"
            )

    if analysis["correlations"]:
        for corr in analysis["correlations"]:
            parts.append(
                f"关联: {corr['col_a']} 与 {corr['col_b']} "
                f"相关系数 {corr['correlation']} ({corr['strength']})"
            )

    if not parts:
        parts.append(f"数据集共 {len(rows)} 行, {len(columns)} 列")

    return "\n".join(parts)


if __name__ == "__main__":
    # Quick smoke test
    cols = ["product", "sales", "profit"]
    rows = [
        ["A", 100, 20],
        ["B", 200, 45],
        ["C", 150, 30],
        ["D", 300, 60],
        ["E", 250, 50],
    ]
    result = analyze_data(cols, rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if _MPL_AVAILABLE:
        chart = generate_chart(cols, rows, "bar", "Test Chart")
        print("\nChart:", chart)
