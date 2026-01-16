"""Ground truth formula implementations for evaluation.

These functions compute the expected answers from the DataFrame.
Each formula corresponds to a formula_id in questions.py.
"""

from typing import Any

import pandas as pd


def f1_gross_revenue_product_country_quarter(
    df: pd.DataFrame,
    product: str,
    country: str,
    quarter: str,
    year: int,
) -> float:
    """F1: Gross Revenue for specific product/country/quarter.

    Args:
        df: The financial data DataFrame
        product: Product name (e.g., "Product A")
        country: Country name (e.g., "United States")
        quarter: Quarter (e.g., "Q1")
        year: Fiscal year (e.g., 2020)

    Returns:
        Total Gross Revenue amount in USD
    """
    mask = (
        (df["Product"] == product)
        & (df["Country"] == country)
        & (df["Fiscal Quarter"] == quarter)
        & (df["Fiscal Year"] == year)
        & (df["FSLine Statement L2"] == "Gross Revenue")
    )
    return float(df.loc[mask, "Amount in USD"].sum())


def f2_total_line_item(
    df: pd.DataFrame,
    line_item_l2: str,
    quarter: str | None = None,
    year: int | None = None,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F2: Total of a specific line item (L2) with optional filters.

    Args:
        df: The financial data DataFrame
        line_item_l2: FSLine Statement L2 value (e.g., "Marketing Expenses")
        quarter: Optional quarter filter
        year: Optional year filter
        product: Optional product filter
        country: Optional country filter

    Returns:
        Total amount in USD
    """
    mask = df["FSLine Statement L2"] == line_item_l2
    if quarter is not None:
        mask &= df["Fiscal Quarter"] == quarter
    if year is not None:
        mask &= df["Fiscal Year"] == year
    if product is not None:
        mask &= df["Product"] == product
    if country is not None:
        mask &= df["Country"] == country
    return float(df.loc[mask, "Amount in USD"].sum())


def f3_net_revenue(
    df: pd.DataFrame,
    quarter: str | None = None,
    year: int | None = None,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F3: Net Revenue = Gross Revenue + Returns + Adjustments.

    Note: Returns and Adjustments are typically negative values.

    Args:
        df: The financial data DataFrame
        quarter: Optional quarter filter
        year: Optional year filter
        product: Optional product filter
        country: Optional country filter

    Returns:
        Net Revenue amount in USD
    """
    mask = df["FSLine Statement L1"] == "Net Revenue"
    if quarter is not None:
        mask &= df["Fiscal Quarter"] == quarter
    if year is not None:
        mask &= df["Fiscal Year"] == year
    if product is not None:
        mask &= df["Product"] == product
    if country is not None:
        mask &= df["Country"] == country
    return float(df.loc[mask, "Amount in USD"].sum())


def f4_yoy_growth(
    df: pd.DataFrame,
    line_item_l1: str,
    quarter: str,
    year_from: int,
    year_to: int,
    product: str | None = None,
    line_item_l2: str | None = None,
) -> float:
    """F4: Year-over-year growth percentage.

    Args:
        df: The financial data DataFrame
        line_item_l1: FSLine Statement L1 value
        quarter: Quarter to compare
        year_from: Base year
        year_to: Comparison year
        product: Optional product filter
        line_item_l2: Optional L2 filter

    Returns:
        YoY growth as percentage (e.g., 5.0 for 5% growth)
    """
    base_mask = (df["FSLine Statement L1"] == line_item_l1) & (df["Fiscal Quarter"] == quarter)
    if product is not None:
        base_mask &= df["Product"] == product
    if line_item_l2 is not None:
        base_mask &= df["FSLine Statement L2"] == line_item_l2

    from_mask = base_mask & (df["Fiscal Year"] == year_from)
    to_mask = base_mask & (df["Fiscal Year"] == year_to)

    from_value = df.loc[from_mask, "Amount in USD"].sum()
    to_value = df.loc[to_mask, "Amount in USD"].sum()

    if from_value == 0:
        return 0.0
    return float(((to_value - from_value) / from_value) * 100)


def f5_cogs_total(
    df: pd.DataFrame,
    year: int | None = None,
    quarter: str | None = None,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F5: Total Cost of Goods Sold.

    Args:
        df: The financial data DataFrame
        year: Optional year filter
        quarter: Optional quarter filter
        product: Optional product filter
        country: Optional country filter

    Returns:
        Total COGS amount in USD
    """
    mask = df["FSLine Statement L1"] == "Cost of Goods Sold"
    if year is not None:
        mask &= df["Fiscal Year"] == year
    if quarter is not None:
        mask &= df["Fiscal Quarter"] == quarter
    if product is not None:
        mask &= df["Product"] == product
    if country is not None:
        mask &= df["Country"] == country
    return float(df.loc[mask, "Amount in USD"].sum())


def f6_opex_total(
    df: pd.DataFrame,
    year: int | None = None,
    quarter: str | None = None,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F6: Total OPEX (Operating Expenses).

    Args:
        df: The financial data DataFrame
        year: Optional year filter
        quarter: Optional quarter filter
        product: Optional product filter
        country: Optional country filter

    Returns:
        Total OPEX amount in USD
    """
    mask = df["FSLine Statement L1"] == "OPEX"
    if year is not None:
        mask &= df["Fiscal Year"] == year
    if quarter is not None:
        mask &= df["Fiscal Quarter"] == quarter
    if product is not None:
        mask &= df["Product"] == product
    if country is not None:
        mask &= df["Country"] == country
    return float(df.loc[mask, "Amount in USD"].sum())


def f7_operating_margin(
    df: pd.DataFrame,
    quarter: str,
    year: int,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F7: Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue * 100.

    Args:
        df: The financial data DataFrame
        quarter: Quarter
        year: Fiscal year
        product: Optional product filter
        country: Optional country filter

    Returns:
        Operating margin as percentage
    """
    net_revenue = f3_net_revenue(df, quarter, year, product, country)
    cogs = f5_cogs_total(df, year, quarter, product, country)
    opex = f6_opex_total(df, year, quarter, product, country)

    if net_revenue == 0:
        return 0.0
    return float(((net_revenue - cogs - opex) / net_revenue) * 100)


def f8_gross_margin(
    df: pd.DataFrame,
    quarter: str | None = None,
    year: int | None = None,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F8: Gross Margin = (Net Revenue - COGS) / Net Revenue * 100.

    Args:
        df: The financial data DataFrame
        quarter: Optional quarter filter
        year: Optional year filter
        product: Optional product filter
        country: Optional country filter

    Returns:
        Gross margin as percentage
    """
    net_revenue = f3_net_revenue(df, quarter, year, product, country)
    cogs = f5_cogs_total(df, year, quarter, product, country)

    if net_revenue == 0:
        return 0.0
    return float(((net_revenue - cogs) / net_revenue) * 100)


def f9_product_comparison(
    df: pd.DataFrame,
    metric_l1: str,
    product1: str,
    product2: str,
    quarter: str | None = None,
    year: int | None = None,
) -> dict[str, float]:
    """F9: Compare metrics between two products.

    Args:
        df: The financial data DataFrame
        metric_l1: FSLine Statement L1 to compare
        product1: First product
        product2: Second product
        quarter: Optional quarter filter
        year: Optional year filter

    Returns:
        Dict with product names as keys and values
    """
    base_mask = df["FSLine Statement L1"] == metric_l1
    if quarter is not None:
        base_mask &= df["Fiscal Quarter"] == quarter
    if year is not None:
        base_mask &= df["Fiscal Year"] == year

    p1_value = df.loc[base_mask & (df["Product"] == product1), "Amount in USD"].sum()
    p2_value = df.loc[base_mask & (df["Product"] == product2), "Amount in USD"].sum()

    return {product1: float(p1_value), product2: float(p2_value)}


def f10_country_comparison(
    df: pd.DataFrame,
    metric_l1: str,
    country1: str,
    country2: str,
    quarter: str | None = None,
    year: int | None = None,
    product: str | None = None,
) -> dict[str, float]:
    """F10: Compare metrics between two countries.

    Args:
        df: The financial data DataFrame
        metric_l1: FSLine Statement L1 to compare
        country1: First country
        country2: Second country
        quarter: Optional quarter filter
        year: Optional year filter
        product: Optional product filter

    Returns:
        Dict with country names as keys and values
    """
    base_mask = df["FSLine Statement L1"] == metric_l1
    if quarter is not None:
        base_mask &= df["Fiscal Quarter"] == quarter
    if year is not None:
        base_mask &= df["Fiscal Year"] == year
    if product is not None:
        base_mask &= df["Product"] == product

    c1_value = df.loc[base_mask & (df["Country"] == country1), "Amount in USD"].sum()
    c2_value = df.loc[base_mask & (df["Country"] == country2), "Amount in USD"].sum()

    return {country1: float(c1_value), country2: float(c2_value)}


def f11_highest_lowest(
    df: pd.DataFrame,
    metric_l1: str,
    group_by: str,
    quarter: str | None = None,
    year: int | None = None,
    find: str = "highest",
) -> dict[str, Any]:
    """F11: Find highest or lowest value among a group.

    Args:
        df: The financial data DataFrame
        metric_l1: FSLine Statement L1 to analyze
        group_by: Column to group by ("Product" or "Country")
        quarter: Optional quarter filter
        year: Optional year filter
        find: "highest" or "lowest"

    Returns:
        Dict with 'name' and 'value' keys
    """
    mask = df["FSLine Statement L1"] == metric_l1
    if quarter is not None:
        mask &= df["Fiscal Quarter"] == quarter
    if year is not None:
        mask &= df["Fiscal Year"] == year

    grouped = df.loc[mask].groupby(group_by)["Amount in USD"].sum()

    if len(grouped) == 0:
        return {"name": None, "value": 0.0}

    if find == "highest":
        idx = grouped.idxmax()
    else:
        idx = grouped.idxmin()

    return {"name": idx, "value": float(grouped[idx])}


def f12_breakdown(
    df: pd.DataFrame,
    category_l1: str,
    quarter: str | None = None,
    year: int | None = None,
    product: str | None = None,
    country: str | None = None,
) -> dict[str, float]:
    """F12: Breakdown of a category by L2 subcategories.

    Args:
        df: The financial data DataFrame
        category_l1: FSLine Statement L1 category to break down
        quarter: Optional quarter filter
        year: Optional year filter
        product: Optional product filter
        country: Optional country filter

    Returns:
        Dict with L2 names as keys and values
    """
    mask = df["FSLine Statement L1"] == category_l1
    if quarter is not None:
        mask &= df["Fiscal Quarter"] == quarter
    if year is not None:
        mask &= df["Fiscal Year"] == year
    if product is not None:
        mask &= df["Product"] == product
    if country is not None:
        mask &= df["Country"] == country

    grouped = df.loc[mask].groupby("FSLine Statement L2")["Amount in USD"].sum()
    return {str(k): float(v) for k, v in grouped.items()}


def f13_multi_year_total(
    df: pd.DataFrame,
    metric_l1: str,
    year_from: int,
    year_to: int,
    product: str | None = None,
    country: str | None = None,
) -> float:
    """F13: Total across multiple years.

    Args:
        df: The financial data DataFrame
        metric_l1: FSLine Statement L1 to sum
        year_from: Start year (inclusive)
        year_to: End year (inclusive)
        product: Optional product filter
        country: Optional country filter

    Returns:
        Total amount in USD
    """
    mask = (
        (df["FSLine Statement L1"] == metric_l1)
        & (df["Fiscal Year"] >= year_from)
        & (df["Fiscal Year"] <= year_to)
    )
    if product is not None:
        mask &= df["Product"] == product
    if country is not None:
        mask &= df["Country"] == country
    return float(df.loc[mask, "Amount in USD"].sum())


def f14_percentage_of_total(
    df: pd.DataFrame,
    numerator_filter: dict[str, Any],
    denominator_filter: dict[str, Any],
) -> float:
    """F14: Calculate percentage contribution.

    Args:
        df: The financial data DataFrame
        numerator_filter: Dict of column->value filters for numerator
        denominator_filter: Dict of column->value filters for denominator

    Returns:
        Percentage (e.g., 25.0 for 25%)
    """
    num_mask = pd.Series(True, index=df.index)
    for col, val in numerator_filter.items():
        num_mask &= df[col] == val

    denom_mask = pd.Series(True, index=df.index)
    for col, val in denominator_filter.items():
        denom_mask &= df[col] == val

    numerator = df.loc[num_mask, "Amount in USD"].sum()
    denominator = df.loc[denom_mask, "Amount in USD"].sum()

    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100)
