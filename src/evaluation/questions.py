"""Test questions for evaluation with ground truth formulas.

Each question is linked to a ground truth formula that computes the expected answer.
Questions are annotated with:
- difficulty: easy, medium, hard, very_hard, expert, composite, trick
- schema_knowledge: S1-S10 pieces needed (see types.py for definitions)
- formulas: F1-F14 formulas needed (see types.py for definitions)
- answer_type: numeric, text, comparison, or breakdown
- is_trick: True for trick questions testing invalid inputs

Complexity = len(schema_knowledge) + len(formulas)
"""

from src.evaluation.types import Question

# =============================================================================
# QUESTIONS - 60 total with full metadata annotations
# =============================================================================

QUESTIONS: tuple[Question, ...] = (
    # =========================================================================
    # EASY (complexity 2-3): Single lookups, basic L2 items
    # =========================================================================
    # F1: Gross Revenue for specific product/country/quarter
    Question(
        id="Q1",
        text="What was the Gross Revenue for Product A in the United States in Q1 2020?",
        formula_id="F1",
        difficulty="easy",
        schema_knowledge=("S1", "S2", "S4", "S6"),  # Product, Country, Quarter, L2-NetRev
        formulas=("F1",),
        answer_type="numeric",
    ),
    Question(
        id="Q2",
        text="What was the Gross Revenue for Product B in Germany in Q3 2022?",
        formula_id="F1",
        difficulty="easy",
        schema_knowledge=("S1", "S2", "S4", "S6"),
        formulas=("F1",),
        answer_type="numeric",
    ),
    Question(
        id="Q3",
        text="What was the Gross Revenue for Product C in Japan in Q4 2023?",
        formula_id="F1",
        difficulty="easy",
        schema_knowledge=("S1", "S2", "S4", "S6"),
        formulas=("F1",),
        answer_type="numeric",
    ),
    Question(
        id="Q4",
        text="What was the Gross Revenue for Product D in Canada in Q2 2021?",
        formula_id="F1",
        difficulty="easy",
        schema_knowledge=("S1", "S2", "S4", "S6"),
        formulas=("F1",),
        answer_type="numeric",
    ),
    # F2: Total line item across all products/countries for a quarter
    Question(
        id="Q5",
        text="How much did the company spend on Marketing Expenses globally in Q2 2023?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S8"),  # Quarter, L2-OPEX
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q6",
        text="What were the total R&D Expenses across all products in Q1 2024?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S8"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q7",
        text="What was the total Headcount Expenses in Q4 2022?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S8"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q8",
        text="What were the total IT Expenses globally in Q3 2021?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S8"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q9",
        text="What was the total Direct Labor cost in Q1 2023?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S7"),  # Quarter, L2-COGS
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q10",
        text="What was the total Direct Materials cost in Q2 2020?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S7"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    # =========================================================================
    # MEDIUM (complexity 4-5): L1 aggregations, simple formulas
    # =========================================================================
    # F3: Net Revenue calculations
    Question(
        id="Q11",
        text="Calculate the total Net Revenue for all products in Q4 2023",
        formula_id="F3",
        difficulty="medium",
        schema_knowledge=("S4", "S5", "S6"),  # Quarter, L1, L2-NetRev
        formulas=("F3",),
        answer_type="numeric",
    ),
    Question(
        id="Q12",
        text="What was the Net Revenue for Product A across all countries in Q1 2022?",
        formula_id="F3",
        difficulty="medium",
        schema_knowledge=("S1", "S4", "S5", "S6"),
        formulas=("F3",),
        answer_type="numeric",
    ),
    Question(
        id="Q13",
        text="Calculate the Net Revenue for all products in the United States in Q3 2023",
        formula_id="F3",
        difficulty="medium",
        schema_knowledge=("S2", "S4", "S5", "S6"),
        formulas=("F3",),
        answer_type="numeric",
    ),
    # F5: COGS calculations
    Question(
        id="Q18",
        text="What was the total Cost of Goods Sold for Product A in 2023?",
        formula_id="F5",
        difficulty="medium",
        schema_knowledge=("S1", "S3", "S5", "S7"),  # Product, Year, L1, L2-COGS
        formulas=("F5",),
        answer_type="numeric",
    ),
    Question(
        id="Q19",
        text="Calculate the total COGS for all products in the United Kingdom in Q2 2022",
        formula_id="F5",
        difficulty="medium",
        schema_knowledge=("S2", "S4", "S5", "S7"),
        formulas=("F5",),
        answer_type="numeric",
    ),
    # F6: OPEX calculations
    Question(
        id="Q21",
        text="What was the total OPEX for Product B across all countries in 2022?",
        formula_id="F6",
        difficulty="medium",
        schema_knowledge=("S1", "S3", "S5", "S8"),  # Product, Year, L1, L2-OPEX
        formulas=("F6",),
        answer_type="numeric",
    ),
    Question(
        id="Q22",
        text="Calculate the total operating expenses in Germany for Q4 2023",
        formula_id="F6",
        difficulty="medium",
        schema_knowledge=("S2", "S4", "S5", "S8"),
        formulas=("F6",),
        answer_type="numeric",
    ),
    # F9: Product comparisons
    Question(
        id="Q29",
        text="Compare the Gross Revenue between Product A and Product B in Q1 2023",
        formula_id="F9",
        difficulty="medium",
        schema_knowledge=("S1", "S4", "S6"),
        formulas=("F1", "F9"),
        answer_type="comparison",
    ),
    Question(
        id="Q30",
        text="Which product had higher COGS in Q4 2022: Product C or Product D?",
        formula_id="F9",
        difficulty="medium",
        schema_knowledge=("S1", "S4", "S5", "S7"),
        formulas=("F5", "F9"),
        answer_type="comparison",
    ),
    # F10: Country comparisons
    Question(
        id="Q31",
        text="Compare the total revenue between United States and Germany in Q2 2023",
        formula_id="F10",
        difficulty="medium",
        schema_knowledge=("S2", "S4", "S5", "S6"),
        formulas=("F3", "F10"),
        answer_type="comparison",
    ),
    Question(
        id="Q32",
        text="Which country had the highest Marketing Expenses for Product A in 2022?",
        formula_id="F10",
        difficulty="medium",
        schema_knowledge=("S1", "S2", "S3", "S8"),
        formulas=("F2", "F10"),
        answer_type="text",
    ),
    # F12: Breakdown analyses
    Question(
        id="Q20",
        text="What was the COGS breakdown (Direct Labor, Materials, Overhead) for Product C in Q1 2024?",
        formula_id="F12",
        difficulty="medium",
        schema_knowledge=("S1", "S4", "S5", "S7"),
        formulas=("F12",),
        answer_type="breakdown",
    ),
    Question(
        id="Q23",
        text="What was the OPEX breakdown by category for Product D in Q3 2022?",
        formula_id="F12",
        difficulty="medium",
        schema_knowledge=("S1", "S4", "S5", "S8"),
        formulas=("F12",),
        answer_type="breakdown",
    ),
    Question(
        id="Q36",
        text="Show the OPEX breakdown by expense category for all products in Q2 2023",
        formula_id="F12",
        difficulty="medium",
        schema_knowledge=("S4", "S5", "S8"),
        formulas=("F12",),
        answer_type="breakdown",
    ),
    Question(
        id="Q37",
        text="What is the breakdown of Net Revenue components (Gross, Returns, Adjustments) for Product A in Q4 2023?",
        formula_id="F12",
        difficulty="medium",
        schema_knowledge=("S1", "S4", "S5", "S6"),
        formulas=("F12",),
        answer_type="breakdown",
    ),
    # F13: Multi-year totals
    Question(
        id="Q38",
        text="What was the total Gross Revenue for Product A from 2020 to 2024?",
        formula_id="F13",
        difficulty="medium",
        schema_knowledge=("S1", "S3", "S6"),
        formulas=("F13",),
        answer_type="numeric",
    ),
    Question(
        id="Q39",
        text="Calculate the total OPEX across all years for Product C",
        formula_id="F13",
        difficulty="medium",
        schema_knowledge=("S1", "S3", "S5", "S8"),
        formulas=("F13",),
        answer_type="numeric",
    ),
    # =========================================================================
    # HARD (complexity 5-7): Ratios, YoY, single-period comparisons
    # =========================================================================
    # F4: Year-over-year growth
    Question(
        id="Q14",
        text="What was the year-over-year growth in total OPEX between Q1 2022 and Q1 2023?",
        formula_id="F4",
        difficulty="hard",
        schema_knowledge=("S3", "S4", "S5", "S8"),
        formulas=("F6", "F4"),
        answer_type="numeric",
    ),
    Question(
        id="Q15",
        text="Calculate the YoY growth in Gross Revenue for Product B between Q2 2021 and Q2 2022",
        formula_id="F4",
        difficulty="hard",
        schema_knowledge=("S1", "S3", "S4", "S6"),
        formulas=("F1", "F4"),
        answer_type="numeric",
    ),
    Question(
        id="Q16",
        text="What was the year-over-year change in Marketing Expenses between Q3 2022 and Q3 2023?",
        formula_id="F4",
        difficulty="hard",
        schema_knowledge=("S3", "S4", "S8"),
        formulas=("F2", "F4"),
        answer_type="numeric",
    ),
    Question(
        id="Q17",
        text="Calculate the YoY growth in total COGS between Q4 2020 and Q4 2021",
        formula_id="F4",
        difficulty="hard",
        schema_knowledge=("S3", "S4", "S5", "S7"),
        formulas=("F5", "F4"),
        answer_type="numeric",
    ),
    # F8: Gross margin
    Question(
        id="Q27",
        text="What was the gross margin for Product B in Q2 2023?",
        formula_id="F8",
        difficulty="hard",
        schema_knowledge=("S1", "S4", "S5", "S6", "S7"),
        formulas=("F3", "F5", "F8"),
        answer_type="numeric",
    ),
    Question(
        id="Q28",
        text="Calculate the gross margin for Product D in Japan in Q1 2022",
        formula_id="F8",
        difficulty="hard",
        schema_knowledge=("S1", "S2", "S4", "S5", "S6", "S7"),
        formulas=("F3", "F5", "F8"),
        answer_type="numeric",
    ),
    # F11: Highest/lowest calculations
    Question(
        id="Q33",
        text="Which product had the highest operating margin in Q3 2023?",
        formula_id="F11",
        difficulty="hard",
        schema_knowledge=("S1", "S4", "S5", "S6", "S7", "S8"),
        formulas=("F7", "F11"),
        answer_type="text",
    ),
    Question(
        id="Q34",
        text="Which country had the lowest OPEX for Product B in Q1 2024?",
        formula_id="F11",
        difficulty="hard",
        schema_knowledge=("S1", "S2", "S4", "S5", "S8"),
        formulas=("F6", "F11"),
        answer_type="text",
    ),
    Question(
        id="Q35",
        text="Which product had the highest Gross Revenue in the United States in 2023?",
        formula_id="F11",
        difficulty="hard",
        schema_knowledge=("S1", "S2", "S3", "S6"),
        formulas=("F1", "F11"),
        answer_type="text",
    ),
    # F14: Percentage of total
    Question(
        id="Q40",
        text="What percentage of total 2023 revenue came from Product B?",
        formula_id="F14",
        difficulty="hard",
        schema_knowledge=("S1", "S3", "S5", "S6"),
        formulas=("F3", "F14"),
        answer_type="numeric",
    ),
    Question(
        id="Q41",
        text="What percentage of Q1 2024 OPEX was Marketing Expenses?",
        formula_id="F14",
        difficulty="hard",
        schema_knowledge=("S4", "S5", "S8"),
        formulas=("F2", "F6", "F14"),
        answer_type="numeric",
    ),
    Question(
        id="Q47",
        text="Which quarter in 2023 had the highest total Gross Revenue?",
        formula_id="F11",
        difficulty="hard",
        schema_knowledge=("S3", "S4", "S6"),
        formulas=("F1", "F11"),
        answer_type="text",
    ),
    Question(
        id="Q50",
        text="What was the YoY growth in Interest Income between 2022 and 2023?",
        formula_id="F4",
        difficulty="hard",
        schema_knowledge=("S3", "S9"),  # Year, L2-Other
        formulas=("F2", "F4"),
        answer_type="numeric",
    ),
    # =========================================================================
    # VERY HARD (complexity 7-9): Combined formulas, multi-product
    # =========================================================================
    # F7: Operating margin (requires F3, F5, F6)
    Question(
        id="Q24",
        text="What was the operating margin for Product C in Q3 2023?",
        formula_id="F7",
        difficulty="very_hard",
        schema_knowledge=("S1", "S4", "S5", "S6", "S7", "S8"),
        formulas=("F3", "F5", "F6", "F7"),
        answer_type="numeric",
    ),
    Question(
        id="Q25",
        text="Calculate the operating margin for Product A in the United States in Q1 2024",
        formula_id="F7",
        difficulty="very_hard",
        schema_knowledge=("S1", "S2", "S4", "S5", "S6", "S7", "S8"),
        formulas=("F3", "F5", "F6", "F7"),
        answer_type="numeric",
    ),
    Question(
        id="Q26",
        text="What was the operating margin for all products combined in Q4 2022?",
        formula_id="F7",
        difficulty="very_hard",
        schema_knowledge=("S4", "S5", "S6", "S7", "S8"),
        formulas=("F3", "F5", "F6", "F7"),
        answer_type="numeric",
    ),
    Question(
        id="Q43",
        text="Compare the Cost of Goods Sold as a percentage of Gross Revenue between 2020 and 2024 for Product B",
        formula_id="F8",
        difficulty="very_hard",
        schema_knowledge=("S1", "S3", "S5", "S6", "S7"),
        formulas=("F1", "F5", "F8", "F4"),
        answer_type="comparison",
    ),
    Question(
        id="Q48",
        text="What was the average quarterly OPEX for Product B in 2022?",
        formula_id="F6",
        difficulty="very_hard",
        schema_knowledge=("S1", "S3", "S4", "S5", "S8"),
        formulas=("F6",),
        answer_type="numeric",
    ),
    Question(
        id="Q56",
        text="What percentage of Product C's 2023 total operating costs (COGS + OPEX) was Direct Materials?",
        formula_id="F14",
        difficulty="very_hard",
        schema_knowledge=("S1", "S3", "S5", "S7"),
        formulas=("F5", "F6", "F2", "F14"),
        answer_type="numeric",
    ),
    Question(
        id="Q57",
        text="Compare Q1 and Q4 2023 Gross Revenue for Product D",
        formula_id="F9",
        difficulty="very_hard",
        schema_knowledge=("S1", "S3", "S4", "S6"),
        formulas=("F1", "F9"),
        answer_type="comparison",
    ),
    # =========================================================================
    # EXPERT (complexity 10-12): Multi-product + multi-period + formula chains
    # =========================================================================
    Question(
        id="Q59",
        text="Which product had the most consistent quarterly revenue in 2023 (lowest variance)?",
        formula_id="F11",
        difficulty="expert",
        schema_knowledge=("S1", "S3", "S4", "S6"),
        formulas=("F1", "F11"),
        answer_type="text",
    ),
    # =========================================================================
    # ADDITIONAL COVERAGE QUESTIONS
    # =========================================================================
    Question(
        id="Q42",
        text="What was the foreign exchange impact for Product C across all countries in 2024?",
        formula_id="F2",
        difficulty="medium",
        schema_knowledge=("S1", "S3", "S9"),  # Product, Year, L2-Other
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q44",
        text="What was the total Interest Expense in Q3 2023?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S4", "S9"),  # Quarter, L2-Other
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q45",
        text="Calculate the Returns and Refunds for Product D in Australia in Q2 2022",
        formula_id="F1",
        difficulty="easy",
        schema_knowledge=("S1", "S2", "S4", "S6"),
        formulas=("F1",),
        answer_type="numeric",
    ),
    Question(
        id="Q46",
        text="What was the Manufacturing Overhead for Product A in all countries in Q1 2021?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S1", "S4", "S7"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q49",
        text="Calculate the total General & Administrative expenses for Japan in 2023",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S2", "S3", "S8"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q54",
        text="What was the Sales Expenses for Product A in Q4 2021?",
        formula_id="F2",
        difficulty="easy",
        schema_knowledge=("S1", "S4", "S8"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q55",
        text="Calculate the total Revenue Adjustment for all products in 2023",
        formula_id="F2",
        difficulty="medium",
        schema_knowledge=("S3", "S6"),  # Year, L2-NetRev
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q58",
        text="What was the Foreign Exchange Gain/Loss for the United Kingdom in 2024?",
        formula_id="F2",
        difficulty="medium",
        schema_knowledge=("S2", "S3", "S9"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    Question(
        id="Q60",
        text="What was the total Other Income/Expenses category for all products in Q2 2022?",
        formula_id="F2",
        difficulty="medium",
        schema_knowledge=("S4", "S5", "S9"),
        formulas=("F2",),
        answer_type="numeric",
    ),
    # =========================================================================
    # TRICK QUESTIONS (test invalid inputs)
    # =========================================================================
    Question(
        id="Q51",
        text="What was the total revenue for Product E in Q1 2023?",
        formula_id="F1",  # Should detect invalid product
        difficulty="trick",
        schema_knowledge=("S1",),  # Tests S1 knowledge (Products = A,B,C,D only)
        formulas=(),
        answer_type="text",
        is_trick=True,
    ),
    Question(
        id="Q52",
        text="Calculate the revenue for France in Q2 2024",
        formula_id="F2",  # Should detect invalid country
        difficulty="trick",
        schema_knowledge=("S2",),  # Tests S2 knowledge (valid countries)
        formulas=(),
        answer_type="text",
        is_trick=True,
    ),
    Question(
        id="Q53",
        text="What was the Employee Headcount in Japan for Q2 2024?",
        formula_id="F2",  # Should detect invalid metric (only Headcount Expenses exists)
        difficulty="trick",
        schema_knowledge=("S8",),  # Tests S8 knowledge (OPEX items)
        formulas=(),
        answer_type="text",
        is_trick=True,
    ),
)

# =============================================================================
# QUESTION CATEGORIES
# =============================================================================

# By difficulty level
EASY_QUESTIONS = tuple(q for q in QUESTIONS if q.difficulty == "easy")
MEDIUM_QUESTIONS = tuple(q for q in QUESTIONS if q.difficulty == "medium")
HARD_QUESTIONS = tuple(q for q in QUESTIONS if q.difficulty == "hard")
VERY_HARD_QUESTIONS = tuple(q for q in QUESTIONS if q.difficulty == "very_hard")
EXPERT_QUESTIONS = tuple(q for q in QUESTIONS if q.difficulty == "expert")
TRICK_QUESTIONS = tuple(q for q in QUESTIONS if q.difficulty == "trick")

# Legacy categories for backward compatibility
SIMPLE_QUESTIONS = EASY_QUESTIONS + MEDIUM_QUESTIONS
FILTERED_QUESTIONS = HARD_QUESTIONS + VERY_HARD_QUESTIONS + EXPERT_QUESTIONS

# Trick question IDs for special handling
TRICK_QUESTION_IDS = {q.id for q in TRICK_QUESTIONS}

# Schema knowledge coverage stats
SCHEMA_COVERAGE = {
    f"S{i}": sum(1 for q in QUESTIONS if f"S{i}" in q.schema_knowledge)
    for i in range(1, 11)
}

# Formula coverage stats
FORMULA_COVERAGE = {
    f"F{i}": sum(1 for q in QUESTIONS if f"F{i}" in q.formulas)
    for i in range(1, 15)
}
