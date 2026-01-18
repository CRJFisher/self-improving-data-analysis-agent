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
    metric_l2: str | None = None,
) -> dict[str, float]:
    """F9: Compare metrics between two products.

    Args:
        df: The financial data DataFrame
        metric_l1: FSLine Statement L1 to compare
        product1: First product
        product2: Second product
        quarter: Optional quarter filter
        year: Optional year filter
        metric_l2: Optional FSLine Statement L2 to filter (e.g., "Gross Revenue")

    Returns:
        Dict with product names as keys and values
    """
    base_mask = df["FSLine Statement L1"] == metric_l1
    if metric_l2 is not None:
        base_mask &= df["FSLine Statement L2"] == metric_l2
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
    metric_l2: str | None = None,
) -> float:
    """F13: Total across multiple years.

    Args:
        df: The financial data DataFrame
        metric_l1: FSLine Statement L1 to sum
        year_from: Start year (inclusive)
        year_to: End year (inclusive)
        product: Optional product filter
        country: Optional country filter
        metric_l2: Optional FSLine Statement L2 to filter (e.g., "Gross Revenue")

    Returns:
        Total amount in USD
    """
    mask = (
        (df["FSLine Statement L1"] == metric_l1)
        & (df["Fiscal Year"] >= year_from)
        & (df["Fiscal Year"] <= year_to)
    )
    if metric_l2 is not None:
        mask &= df["FSLine Statement L2"] == metric_l2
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


# =============================================================================
# EXPECTED ANSWER COMPUTATION
# =============================================================================


def compute_expected_answer(
    question_id: str, df: pd.DataFrame
) -> float | dict[str, Any] | None:
    """Compute the expected answer for a question using ground truth formulas.

    Args:
        question_id: The question ID (e.g., "Q1", "Q5")
        df: The financial data DataFrame

    Returns:
        The expected answer (float for numeric, dict for comparisons/breakdowns),
        or None if the question is a trick question or has no mapping.
    """
    # Map question IDs to ground truth computations
    question_ground_truth: dict[str, Any] = {
        # =====================================================================
        # EASY: F1 Gross Revenue lookups
        # =====================================================================
        "Q1": lambda: f1_gross_revenue_product_country_quarter(
            df, "Product A", "United States", "Q1", 2020
        ),
        "Q2": lambda: f1_gross_revenue_product_country_quarter(
            df, "Product B", "Germany", "Q3", 2022
        ),
        "Q3": lambda: f1_gross_revenue_product_country_quarter(
            df, "Product C", "Japan", "Q4", 2023
        ),
        "Q4": lambda: f1_gross_revenue_product_country_quarter(
            df, "Product D", "Canada", "Q2", 2021
        ),
        # =====================================================================
        # EASY: F2 Line item totals
        # =====================================================================
        "Q5": lambda: f2_total_line_item(df, "Marketing Expenses", quarter="Q2", year=2023),
        "Q6": lambda: f2_total_line_item(df, "R&D Expenses", quarter="Q1", year=2024),
        "Q7": lambda: f2_total_line_item(df, "Headcount Expenses", quarter="Q4", year=2022),
        "Q8": lambda: f2_total_line_item(df, "IT Expenses", quarter="Q3", year=2021),
        "Q9": lambda: f2_total_line_item(df, "Direct Labor", quarter="Q1", year=2023),
        "Q10": lambda: f2_total_line_item(df, "Direct Materials", quarter="Q2", year=2020),
        # =====================================================================
        # MEDIUM: F3 Net Revenue
        # =====================================================================
        "Q11": lambda: f3_net_revenue(df, quarter="Q4", year=2023),
        "Q12": lambda: f3_net_revenue(df, quarter="Q1", year=2022, product="Product A"),
        "Q13": lambda: f3_net_revenue(df, quarter="Q3", year=2023, country="United States"),
        # =====================================================================
        # MEDIUM: F5 COGS
        # =====================================================================
        "Q18": lambda: f5_cogs_total(df, year=2023, product="Product A"),
        "Q19": lambda: f5_cogs_total(df, quarter="Q2", year=2022, country="United Kingdom"),
        # =====================================================================
        # MEDIUM: F6 OPEX
        # =====================================================================
        "Q21": lambda: f6_opex_total(df, year=2022, product="Product B"),
        "Q22": lambda: f6_opex_total(df, quarter="Q4", year=2023, country="Germany"),
        # =====================================================================
        # MEDIUM: F12 Breakdown
        # =====================================================================
        "Q20": lambda: f12_breakdown(
            df, "Cost of Goods Sold", quarter="Q1", year=2024, product="Product C"
        ),
        "Q23": lambda: f12_breakdown(df, "OPEX", quarter="Q3", year=2022, product="Product D"),
        "Q36": lambda: f12_breakdown(df, "OPEX", quarter="Q2", year=2023),
        "Q37": lambda: f12_breakdown(df, "Net Revenue", quarter="Q4", year=2023, product="Product A"),
        # =====================================================================
        # MEDIUM: F13 Multi-year totals
        # =====================================================================
        "Q38": lambda: f13_multi_year_total(
            df, "Net Revenue", year_from=2020, year_to=2024, product="Product A", metric_l2="Gross Revenue"
        ),
        "Q39": lambda: f13_multi_year_total(df, "OPEX", year_from=2020, year_to=2024, product="Product C"),
        # =====================================================================
        # MEDIUM: F9 Product comparison
        # =====================================================================
        "Q29": lambda: f9_product_comparison(
            df, "Net Revenue", "Product A", "Product B", quarter="Q1", year=2023, metric_l2="Gross Revenue"
        ),
        "Q30": lambda: f9_product_comparison(
            df, "Cost of Goods Sold", "Product C", "Product D", quarter="Q4", year=2022
        ),
        # =====================================================================
        # MEDIUM: F10 Country comparison
        # =====================================================================
        "Q31": lambda: f10_country_comparison(
            df, "Net Revenue", "United States", "Germany", quarter="Q2", year=2023
        ),
        # =====================================================================
        # HARD: F4 Year-over-year growth
        # =====================================================================
        "Q14": lambda: f4_yoy_growth(df, "OPEX", quarter="Q1", year_from=2022, year_to=2023),
        "Q15": lambda: f4_yoy_growth(
            df, "Net Revenue", quarter="Q2", year_from=2021, year_to=2022,
            product="Product B", line_item_l2="Gross Revenue"
        ),
        "Q16": lambda: f4_yoy_growth(
            df, "OPEX", quarter="Q3", year_from=2022, year_to=2023,
            line_item_l2="Marketing Expenses"
        ),
        "Q17": lambda: f4_yoy_growth(
            df, "Cost of Goods Sold", quarter="Q4", year_from=2020, year_to=2021
        ),
        "Q50": lambda: _compute_yoy_growth_full_year(
            df, "Interest Income", year_from=2022, year_to=2023
        ),
        # =====================================================================
        # HARD: F8 Gross margin
        # =====================================================================
        "Q27": lambda: f8_gross_margin(df, quarter="Q2", year=2023, product="Product B"),
        "Q28": lambda: f8_gross_margin(
            df, quarter="Q1", year=2022, product="Product D", country="Japan"
        ),
        # =====================================================================
        # HARD: F11 Highest/lowest
        # =====================================================================
        "Q33": lambda: _compute_highest_operating_margin_product(df, "Q3", 2023),
        "Q34": lambda: f11_highest_lowest(
            df, "OPEX", group_by="Country", quarter="Q1", year=2024, find="lowest"
        ),
        "Q35": lambda: f11_highest_lowest(
            df, "Net Revenue", group_by="Product", year=2023
        ),
        "Q47": lambda: _compute_highest_gross_revenue_quarter(df, 2023),
        # =====================================================================
        # HARD: F14 Percentage of total
        # =====================================================================
        "Q40": lambda: f14_percentage_of_total(
            df,
            numerator_filter={
                "Product": "Product B",
                "Fiscal Year": 2023,
                "FSLine Statement L1": "Net Revenue",
            },
            denominator_filter={
                "Fiscal Year": 2023,
                "FSLine Statement L1": "Net Revenue",
            },
        ),
        "Q41": lambda: f14_percentage_of_total(
            df,
            numerator_filter={
                "Fiscal Quarter": "Q1",
                "Fiscal Year": 2024,
                "FSLine Statement L2": "Marketing Expenses",
            },
            denominator_filter={
                "Fiscal Quarter": "Q1",
                "Fiscal Year": 2024,
                "FSLine Statement L1": "OPEX",
            },
        ),
        # =====================================================================
        # VERY HARD: F7 Operating margin
        # =====================================================================
        "Q24": lambda: f7_operating_margin(df, quarter="Q3", year=2023, product="Product C"),
        "Q25": lambda: f7_operating_margin(
            df, quarter="Q1", year=2024, product="Product A", country="United States"
        ),
        "Q26": lambda: f7_operating_margin(df, quarter="Q4", year=2022),
        # =====================================================================
        # VERY HARD: Custom calculations
        # =====================================================================
        "Q43": lambda: _compute_cogs_pct_comparison(df, "Product B", 2020, 2024),
        "Q48": lambda: _compute_average_quarterly_opex(df, "Product B", 2022),
        "Q56": lambda: _compute_direct_materials_pct_of_costs(df, "Product C", 2023),
        "Q57": lambda: _compute_quarter_comparison(df, "Product D", "Q1", "Q4", 2023),
        # =====================================================================
        # EXPERT: Custom calculations
        # =====================================================================
        "Q59": lambda: _compute_most_consistent_revenue(df, 2023),
        # =====================================================================
        # ADDITIONAL: F2 various line items
        # =====================================================================
        "Q32": lambda: _compute_highest_marketing_country(df, "Product A", 2022),
        "Q42": lambda: f2_total_line_item(
            df, "Foreign Exchange Gain/Loss", year=2024, product="Product C"
        ),
        "Q44": lambda: f2_total_line_item(df, "Interest Expense", quarter="Q3", year=2023),
        "Q45": lambda: f2_total_line_item(
            df, "Returns and Refunds", quarter="Q2", year=2022,
            product="Product D", country="Australia"
        ),
        "Q46": lambda: f2_total_line_item(
            df, "Manufacturing Overhead", quarter="Q1", year=2021, product="Product A"
        ),
        "Q49": lambda: f2_total_line_item(
            df, "General & Administrative", year=2023, country="Japan"
        ),
        "Q54": lambda: f2_total_line_item(
            df, "Sales Expenses", quarter="Q4", year=2021, product="Product A"
        ),
        "Q55": lambda: f2_total_line_item(df, "Revenue Adjustment", year=2023),
        "Q58": lambda: f2_total_line_item(
            df, "Foreign Exchange Gain/Loss", year=2024, country="United Kingdom"
        ),
        "Q60": lambda: _compute_other_income_expenses_total(df, "Q2", 2022),
        # =====================================================================
        # TRICK QUESTIONS: Return None (handled by EXPECTED_ANSWERS in runner.py)
        # =====================================================================
        # Q51, Q52, Q53 are trick questions - return None to use fallback evaluation
    }

    if question_id in question_ground_truth:
        return question_ground_truth[question_id]()
    return None


# =============================================================================
# HELPER FUNCTIONS FOR COMPLEX QUESTIONS
# =============================================================================


def _compute_highest_operating_margin_product(
    df: pd.DataFrame, quarter: str, year: int
) -> dict[str, Any]:
    """Compute which product has the highest operating margin."""
    products = df["Product"].unique()
    margins = {}
    for product in products:
        margin = f7_operating_margin(df, quarter, year, product=product)
        margins[product] = margin

    best_product = max(margins, key=margins.get)  # type: ignore[arg-type]
    return {"name": best_product, "value": margins[best_product]}


def _compute_highest_gross_revenue_quarter(df: pd.DataFrame, year: int) -> dict[str, Any]:
    """Compute which quarter has the highest gross revenue."""
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    revenues = {}
    for quarter in quarters:
        mask = (
            (df["Fiscal Year"] == year)
            & (df["Fiscal Quarter"] == quarter)
            & (df["FSLine Statement L2"] == "Gross Revenue")
        )
        revenues[quarter] = float(df.loc[mask, "Amount in USD"].sum())

    best_quarter = max(revenues, key=revenues.get)  # type: ignore[arg-type]
    return {"name": best_quarter, "value": revenues[best_quarter]}


def _compute_highest_marketing_country(
    df: pd.DataFrame, product: str, year: int
) -> dict[str, Any]:
    """Compute which country has the highest marketing expenses."""
    mask = (
        (df["Product"] == product)
        & (df["Fiscal Year"] == year)
        & (df["FSLine Statement L2"] == "Marketing Expenses")
    )
    grouped = df.loc[mask].groupby("Country")["Amount in USD"].sum()
    if len(grouped) == 0:
        return {"name": None, "value": 0.0}
    best_country = grouped.idxmax()
    return {"name": best_country, "value": float(grouped[best_country])}


def _compute_cogs_pct_comparison(
    df: pd.DataFrame, product: str, year1: int, year2: int
) -> dict[str, float]:
    """Compare COGS as percentage of Gross Revenue between two years."""
    result = {}
    for year in [year1, year2]:
        gross_rev_mask = (
            (df["Product"] == product)
            & (df["Fiscal Year"] == year)
            & (df["FSLine Statement L2"] == "Gross Revenue")
        )
        cogs_mask = (
            (df["Product"] == product)
            & (df["Fiscal Year"] == year)
            & (df["FSLine Statement L1"] == "Cost of Goods Sold")
        )
        gross_rev = df.loc[gross_rev_mask, "Amount in USD"].sum()
        cogs = df.loc[cogs_mask, "Amount in USD"].sum()
        if gross_rev == 0:
            result[str(year)] = 0.0
        else:
            result[str(year)] = float((cogs / gross_rev) * 100)
    return result


def _compute_average_quarterly_opex(df: pd.DataFrame, product: str, year: int) -> float:
    """Compute average quarterly OPEX for a product."""
    total_opex = f6_opex_total(df, year=year, product=product)
    return total_opex / 4.0


def _compute_direct_materials_pct_of_costs(
    df: pd.DataFrame, product: str, year: int
) -> float:
    """Compute Direct Materials as percentage of total costs (COGS + OPEX)."""
    direct_materials = f2_total_line_item(df, "Direct Materials", year=year, product=product)
    total_cogs = f5_cogs_total(df, year=year, product=product)
    total_opex = f6_opex_total(df, year=year, product=product)
    total_costs = total_cogs + total_opex
    if total_costs == 0:
        return 0.0
    return float((direct_materials / total_costs) * 100)


def _compute_quarter_comparison(
    df: pd.DataFrame, product: str, q1: str, q2: str, year: int
) -> dict[str, float]:
    """Compare Gross Revenue between two quarters for a product."""
    mask_base = (df["Product"] == product) & (df["Fiscal Year"] == year)
    mask_q1 = mask_base & (df["Fiscal Quarter"] == q1) & (df["FSLine Statement L2"] == "Gross Revenue")
    mask_q2 = mask_base & (df["Fiscal Quarter"] == q2) & (df["FSLine Statement L2"] == "Gross Revenue")
    return {
        q1: float(df.loc[mask_q1, "Amount in USD"].sum()),
        q2: float(df.loc[mask_q2, "Amount in USD"].sum()),
    }


def _compute_most_consistent_revenue(df: pd.DataFrame, year: int) -> dict[str, Any]:
    """Find product with lowest quarterly revenue variance in a year."""
    import numpy as np

    products = df["Product"].unique()
    variances = {}

    for product in products:
        quarterly_revenues = []
        for quarter in ["Q1", "Q2", "Q3", "Q4"]:
            mask = (
                (df["Product"] == product)
                & (df["Fiscal Year"] == year)
                & (df["Fiscal Quarter"] == quarter)
                & (df["FSLine Statement L2"] == "Gross Revenue")
            )
            quarterly_revenues.append(df.loc[mask, "Amount in USD"].sum())
        variances[product] = float(np.var(quarterly_revenues))

    most_consistent = min(variances, key=variances.get)  # type: ignore[arg-type]
    return {"name": most_consistent, "variance": variances[most_consistent]}


def _compute_other_income_expenses_total(
    df: pd.DataFrame, quarter: str, year: int
) -> float:
    """Compute total Other Income/Expenses for a quarter."""
    mask = (
        (df["Fiscal Quarter"] == quarter)
        & (df["Fiscal Year"] == year)
        & (df["FSLine Statement L1"] == "Other Income/Expenses")
    )
    return float(df.loc[mask, "Amount in USD"].sum())


def _compute_yoy_growth_full_year(
    df: pd.DataFrame, line_item_l2: str, year_from: int, year_to: int
) -> float:
    """Compute year-over-year growth for a full year (all quarters)."""
    from_mask = (df["Fiscal Year"] == year_from) & (df["FSLine Statement L2"] == line_item_l2)
    to_mask = (df["Fiscal Year"] == year_to) & (df["FSLine Statement L2"] == line_item_l2)

    from_value = df.loc[from_mask, "Amount in USD"].sum()
    to_value = df.loc[to_mask, "Amount in USD"].sum()

    if from_value == 0:
        return 0.0
    return float(((to_value - from_value) / from_value) * 100)
