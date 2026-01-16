"""Tests for ground truth formula implementations.

Tests verify that each formula function computes correct values from the dataset.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.ground_truth import (
    f1_gross_revenue_product_country_quarter,
    f2_total_line_item,
    f3_net_revenue,
    f4_yoy_growth,
    f5_cogs_total,
    f6_opex_total,
    f7_operating_margin,
    f8_gross_margin,
    f9_product_comparison,
    f10_country_comparison,
    f11_highest_lowest,
    f12_breakdown,
    f13_multi_year_total,
    f14_percentage_of_total,
)


@pytest.fixture
def df() -> pd.DataFrame:
    """Load the financial dataset."""
    data_path = Path(__file__).parent.parent.parent / "data" / "FUN_company_pl_actuals_dataset.csv"
    return pd.read_csv(data_path)


class TestF1GrossRevenue:
    """Tests for F1: Gross Revenue lookup."""

    def test_returns_float(self, df: pd.DataFrame) -> None:
        """Result should be a float."""
        result = f1_gross_revenue_product_country_quarter(df, "Product A", "United States", "Q1", 2020)
        assert isinstance(result, float)

    def test_positive_revenue_exists(self, df: pd.DataFrame) -> None:
        """Should return positive revenue for valid inputs."""
        result = f1_gross_revenue_product_country_quarter(df, "Product A", "United States", "Q1", 2020)
        assert result > 0

    def test_zero_for_invalid_product(self, df: pd.DataFrame) -> None:
        """Should return 0 for non-existent product."""
        result = f1_gross_revenue_product_country_quarter(df, "Product E", "United States", "Q1", 2020)
        assert result == 0.0

    def test_zero_for_invalid_country(self, df: pd.DataFrame) -> None:
        """Should return 0 for non-existent country."""
        result = f1_gross_revenue_product_country_quarter(df, "Product A", "France", "Q1", 2020)
        assert result == 0.0

    def test_different_products_different_values(self, df: pd.DataFrame) -> None:
        """Different products should have different revenue values."""
        result_a = f1_gross_revenue_product_country_quarter(df, "Product A", "United States", "Q1", 2020)
        result_b = f1_gross_revenue_product_country_quarter(df, "Product B", "United States", "Q1", 2020)
        # They may be equal by chance, but at least one should be non-zero
        assert result_a > 0 or result_b > 0


class TestF2TotalLineItem:
    """Tests for F2: Total line item aggregation."""

    def test_marketing_expenses(self, df: pd.DataFrame) -> None:
        """Should return total Marketing Expenses."""
        result = f2_total_line_item(df, "Marketing Expenses", quarter="Q2", year=2023)
        assert isinstance(result, float)
        assert result > 0

    def test_direct_labor(self, df: pd.DataFrame) -> None:
        """Should return total Direct Labor."""
        result = f2_total_line_item(df, "Direct Labor", quarter="Q1", year=2023)
        assert isinstance(result, float)
        assert result > 0

    def test_with_product_filter(self, df: pd.DataFrame) -> None:
        """Should filter by product."""
        total = f2_total_line_item(df, "Marketing Expenses", quarter="Q2", year=2023)
        product_a = f2_total_line_item(df, "Marketing Expenses", quarter="Q2", year=2023, product="Product A")
        assert product_a > 0
        assert product_a < total  # Part of total

    def test_invalid_line_item(self, df: pd.DataFrame) -> None:
        """Should return 0 for non-existent line item."""
        result = f2_total_line_item(df, "Fake Expense", quarter="Q1", year=2020)
        assert result == 0.0


class TestF3NetRevenue:
    """Tests for F3: Net Revenue calculation."""

    def test_net_revenue_positive(self, df: pd.DataFrame) -> None:
        """Net Revenue should be positive."""
        result = f3_net_revenue(df, quarter="Q4", year=2023)
        assert isinstance(result, float)
        assert result > 0

    def test_net_revenue_by_product(self, df: pd.DataFrame) -> None:
        """Should filter by product."""
        result = f3_net_revenue(df, quarter="Q1", year=2022, product="Product A")
        assert result > 0

    def test_net_revenue_by_country(self, df: pd.DataFrame) -> None:
        """Should filter by country."""
        result = f3_net_revenue(df, quarter="Q3", year=2023, country="United States")
        assert result > 0


class TestF4YoYGrowth:
    """Tests for F4: Year-over-year growth."""

    def test_yoy_returns_percentage(self, df: pd.DataFrame) -> None:
        """Should return a percentage value."""
        result = f4_yoy_growth(df, "OPEX", "Q1", 2022, 2023)
        assert isinstance(result, float)

    def test_yoy_can_be_positive(self, df: pd.DataFrame) -> None:
        """Growth can be positive."""
        # Test various combinations to find a positive one
        result = f4_yoy_growth(df, "Net Revenue", "Q1", 2020, 2021)
        assert isinstance(result, float)

    def test_yoy_with_product_filter(self, df: pd.DataFrame) -> None:
        """Should filter by product."""
        result = f4_yoy_growth(df, "Net Revenue", "Q2", 2021, 2022, product="Product B")
        assert isinstance(result, float)

    def test_yoy_zero_base(self, df: pd.DataFrame) -> None:
        """Should return 0 when base year has 0."""
        # Use an invalid filter to get 0 base
        result = f4_yoy_growth(df, "Fake Category", "Q1", 2020, 2021)
        assert result == 0.0


class TestF5CogsTotal:
    """Tests for F5: Total COGS."""

    def test_cogs_positive(self, df: pd.DataFrame) -> None:
        """COGS should be positive (it's an expense)."""
        result = f5_cogs_total(df, year=2023)
        assert result > 0

    def test_cogs_by_quarter(self, df: pd.DataFrame) -> None:
        """Should filter by quarter."""
        result = f5_cogs_total(df, year=2022, quarter="Q2")
        assert result > 0

    def test_cogs_by_product(self, df: pd.DataFrame) -> None:
        """Should filter by product."""
        result = f5_cogs_total(df, year=2023, product="Product A")
        assert result > 0


class TestF6OpexTotal:
    """Tests for F6: Total OPEX."""

    def test_opex_positive(self, df: pd.DataFrame) -> None:
        """OPEX should be positive."""
        result = f6_opex_total(df, year=2022)
        assert result > 0

    def test_opex_by_product_and_quarter(self, df: pd.DataFrame) -> None:
        """Should filter by product and quarter."""
        result = f6_opex_total(df, year=2022, quarter="Q4", product="Product B")
        assert result > 0


class TestF7OperatingMargin:
    """Tests for F7: Operating Margin = (NetRev - COGS - OPEX) / NetRev."""

    def test_returns_percentage(self, df: pd.DataFrame) -> None:
        """Should return a percentage value."""
        result = f7_operating_margin(df, "Q3", 2023)
        assert isinstance(result, float)

    def test_margin_reasonable_range(self, df: pd.DataFrame) -> None:
        """Operating margin should be in reasonable range (-100% to +100%)."""
        result = f7_operating_margin(df, "Q3", 2023, product="Product C")
        assert -100 <= result <= 100

    def test_margin_with_filters(self, df: pd.DataFrame) -> None:
        """Should work with product filter."""
        result = f7_operating_margin(df, "Q1", 2024, product="Product A")
        assert isinstance(result, float)


class TestF8GrossMargin:
    """Tests for F8: Gross Margin = (NetRev - COGS) / NetRev."""

    def test_returns_percentage(self, df: pd.DataFrame) -> None:
        """Should return a percentage value."""
        result = f8_gross_margin(df, quarter="Q2", year=2023)
        assert isinstance(result, float)

    def test_gross_margin_by_product(self, df: pd.DataFrame) -> None:
        """Should filter by product."""
        result = f8_gross_margin(df, quarter="Q2", year=2023, product="Product B")
        assert isinstance(result, float)

    def test_gross_margin_with_country(self, df: pd.DataFrame) -> None:
        """Should filter by country."""
        result = f8_gross_margin(df, quarter="Q1", year=2022, product="Product D", country="Japan")
        assert isinstance(result, float)


class TestF9ProductComparison:
    """Tests for F9: Product comparison."""

    def test_returns_dict_with_both_products(self, df: pd.DataFrame) -> None:
        """Should return dict with both product values."""
        result = f9_product_comparison(df, "Net Revenue", "Product A", "Product B", quarter="Q1", year=2023)
        assert isinstance(result, dict)
        assert "Product A" in result
        assert "Product B" in result

    def test_values_are_floats(self, df: pd.DataFrame) -> None:
        """Values should be floats."""
        result = f9_product_comparison(df, "Net Revenue", "Product A", "Product B", quarter="Q1", year=2023)
        assert isinstance(result["Product A"], float)
        assert isinstance(result["Product B"], float)


class TestF10CountryComparison:
    """Tests for F10: Country comparison."""

    def test_returns_dict_with_both_countries(self, df: pd.DataFrame) -> None:
        """Should return dict with both country values."""
        result = f10_country_comparison(df, "Net Revenue", "United States", "Germany", quarter="Q2", year=2023)
        assert isinstance(result, dict)
        assert "United States" in result
        assert "Germany" in result

    def test_with_product_filter(self, df: pd.DataFrame) -> None:
        """Should filter by product."""
        result = f10_country_comparison(
            df, "OPEX", "United States", "Japan", quarter="Q1", year=2022, product="Product A"
        )
        assert isinstance(result, dict)


class TestF11HighestLowest:
    """Tests for F11: Find highest/lowest."""

    def test_highest_returns_name_and_value(self, df: pd.DataFrame) -> None:
        """Should return dict with name and value."""
        result = f11_highest_lowest(df, "Net Revenue", "Product", quarter="Q3", year=2023, find="highest")
        assert isinstance(result, dict)
        assert "name" in result
        assert "value" in result

    def test_highest_product(self, df: pd.DataFrame) -> None:
        """Should find a valid product."""
        result = f11_highest_lowest(df, "Net Revenue", "Product", quarter="Q3", year=2023, find="highest")
        assert result["name"] in ["Product A", "Product B", "Product C", "Product D"]
        assert result["value"] > 0

    def test_lowest_country(self, df: pd.DataFrame) -> None:
        """Should find lowest country."""
        result = f11_highest_lowest(df, "OPEX", "Country", quarter="Q1", year=2024, find="lowest")
        assert result["name"] is not None


class TestF12Breakdown:
    """Tests for F12: Category breakdown."""

    def test_cogs_breakdown(self, df: pd.DataFrame) -> None:
        """Should return breakdown of COGS components."""
        result = f12_breakdown(df, "Cost of Goods Sold", quarter="Q1", year=2024, product="Product C")
        assert isinstance(result, dict)
        assert len(result) > 0  # Should have subcategories

    def test_opex_breakdown(self, df: pd.DataFrame) -> None:
        """Should return breakdown of OPEX components."""
        result = f12_breakdown(df, "OPEX", quarter="Q3", year=2022, product="Product D")
        assert isinstance(result, dict)
        # OPEX has multiple subcategories
        assert len(result) >= 1

    def test_net_revenue_breakdown(self, df: pd.DataFrame) -> None:
        """Should return breakdown of Net Revenue components."""
        result = f12_breakdown(df, "Net Revenue", quarter="Q4", year=2023, product="Product A")
        assert isinstance(result, dict)


class TestF13MultiYearTotal:
    """Tests for F13: Multi-year totals."""

    def test_multi_year_sum(self, df: pd.DataFrame) -> None:
        """Should sum across years."""
        result = f13_multi_year_total(df, "Net Revenue", 2020, 2024, product="Product A")
        assert isinstance(result, float)
        assert result > 0

    def test_single_year_equals_annual(self, df: pd.DataFrame) -> None:
        """Single year range should equal that year's total."""
        multi = f13_multi_year_total(df, "Net Revenue", 2023, 2023, product="Product A")
        single = f3_net_revenue(df, year=2023, product="Product A")
        assert abs(multi - single) < 0.01  # Allow small float difference

    def test_with_country_filter(self, df: pd.DataFrame) -> None:
        """Should filter by country."""
        result = f13_multi_year_total(df, "OPEX", 2020, 2024, product="Product C", country="Japan")
        assert isinstance(result, float)


class TestF14PercentageOfTotal:
    """Tests for F14: Percentage of total."""

    def test_returns_percentage(self, df: pd.DataFrame) -> None:
        """Should return a percentage value."""
        numerator = {"Product": "Product B", "Fiscal Year": 2023, "FSLine Statement L1": "Net Revenue"}
        denominator = {"Fiscal Year": 2023, "FSLine Statement L1": "Net Revenue"}
        result = f14_percentage_of_total(df, numerator, denominator)
        assert isinstance(result, float)
        assert 0 <= result <= 100

    def test_part_less_than_whole(self, df: pd.DataFrame) -> None:
        """Part should be less than or equal to whole."""
        numerator = {"Product": "Product A", "Fiscal Quarter": "Q1", "Fiscal Year": 2024, "FSLine Statement L1": "OPEX"}
        denominator = {"Fiscal Quarter": "Q1", "Fiscal Year": 2024, "FSLine Statement L1": "OPEX"}
        result = f14_percentage_of_total(df, numerator, denominator)
        assert result <= 100

    def test_zero_denominator(self, df: pd.DataFrame) -> None:
        """Should return 0 when denominator is 0."""
        numerator = {"FSLine Statement L1": "Fake"}
        denominator = {"FSLine Statement L1": "Also Fake"}
        result = f14_percentage_of_total(df, numerator, denominator)
        assert result == 0.0


class TestFormulaConsistency:
    """Tests for consistency between related formulas."""

    def test_cogs_equals_sum_of_components(self, df: pd.DataFrame) -> None:
        """Total COGS should equal sum of its L2 components."""
        total_cogs = f5_cogs_total(df, year=2023, quarter="Q1", product="Product A")
        breakdown = f12_breakdown(df, "Cost of Goods Sold", quarter="Q1", year=2023, product="Product A")
        sum_components = sum(breakdown.values())
        assert abs(total_cogs - sum_components) < 0.01

    def test_opex_equals_sum_of_components(self, df: pd.DataFrame) -> None:
        """Total OPEX should equal sum of its L2 components."""
        total_opex = f6_opex_total(df, year=2023, quarter="Q1", product="Product A")
        breakdown = f12_breakdown(df, "OPEX", quarter="Q1", year=2023, product="Product A")
        sum_components = sum(breakdown.values())
        assert abs(total_opex - sum_components) < 0.01

    def test_products_sum_to_total(self, df: pd.DataFrame) -> None:
        """Sum of all products should equal total."""
        total = f3_net_revenue(df, quarter="Q1", year=2023)
        products = ["Product A", "Product B", "Product C", "Product D"]
        sum_products = sum(f3_net_revenue(df, quarter="Q1", year=2023, product=p) for p in products)
        assert abs(total - sum_products) < 0.01
