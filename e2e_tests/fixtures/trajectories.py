"""Captured trajectory test data for learning loop testing.

These trajectories represent realistic agent execution patterns captured from
real user-interaction agent runs. They are used to test the learning loop
in isolation without requiring live API calls.

Trajectory scenarios:
1. ERROR_THEN_RECOVERY: Agent makes an error, then recovers - should learn helper
2. SUCCESS_NO_ERROR: Clean execution with no errors - may or may not create helper
3. EMPTY_RESULT: Query returns no data - should learn validation helper
4. COMPLEX_CALCULATION: Multi-step calculation - should learn processing helper
5. INVALID_PRODUCT: Trick question with non-existent product - should learn validation
6. WITH_CORRECTION: User provides correction feedback - should learn from correction
7. WITH_CLARIFICATION: User provides clarification - should save knowledge
"""

from src.agent.trajectory import (
    AgentOutput,
    ToolCall,
    Trajectory,
    UserFeedback,
    UserInput,
)
from src.errors.detection import DetectedError


# Scenario 1: Error then recovery - agent made KeyError, then fixed it
# Expected: Learning loop should create a helper to prevent similar errors
TRAJECTORY_ERROR_THEN_RECOVERY = Trajectory(
    messages=(
        UserInput(content="What was the Gross Revenue for Product A in the United States in Q1 2020?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Filter for Product A, US, Q1 2020
    mask = (df["Product"] == "Product A") & (df["Country"] == "United States") & (df["Quarter"] == "Q1") & (df["Year"] == 2020)
    result = df.loc[mask, "Revenue"].sum()
    return f"Gross Revenue: ${result:,.2f}"'''
            },
            result="KeyError: 'Quarter'",
            is_error=True,
        ),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Check column names first
    print("Columns:", df.columns.tolist())
    # Filter using correct column names
    mask = (
        (df["Product"] == "Product A") &
        (df["Country"] == "United States") &
        (df["Fiscal Quarter"] == "Q1") &
        (df["Fiscal Year"] == 2020) &
        (df["FSLine Statement L2"] == "Gross Revenue")
    )
    result = df.loc[mask, "Amount in USD"].sum()
    return f"Gross Revenue: ${result:,.2f}"'''
            },
            result="Columns: ['Fiscal Year', 'Fiscal Quarter', 'Fiscal Period', 'FSLine Statement L1', 'FSLine Statement L2', 'Product', 'Country', 'Currency', 'Amount in Local Currency', 'Amount in USD', 'Version']\nGross Revenue: $1,344,323.16",
            is_error=False,
        ),
        AgentOutput(content="The Gross Revenue for Product A in the United States in Q1 2020 was **$1,344,323.16**."),
    ),
    error=DetectedError(
        error_type="execution_error",
        message="Code execution failed",
        code_executed='def analyze(df):\n    mask = (df["Product"] == "Product A") & (df["Country"] == "United States") & (df["Quarter"] == "Q1") & (df["Year"] == 2020)\n    result = df.loc[mask, "Revenue"].sum()\n    return f"Gross Revenue: ${result:,.2f}"',
        result_content="KeyError: 'Quarter'",
    ),
)


# Scenario 2: Clean success with no errors
# Expected: Learning loop may still create helper if pattern is reusable
TRAJECTORY_SUCCESS_NO_ERROR = Trajectory(
    messages=(
        UserInput(content="How much did the company spend on Marketing Expenses globally in Q2 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Filter for Marketing Expenses in Q2 2023 across all countries
    mask = (
        (df["FSLine Statement L2"] == "Marketing Expenses") &
        (df["Fiscal Quarter"] == "Q2") &
        (df["Fiscal Year"] == 2023)
    )
    result = df.loc[mask, "Amount in USD"].sum()
    return f"Total Marketing Expenses: ${result:,.2f}"'''
            },
            result="Total Marketing Expenses: $1,694,527.61",
            is_error=False,
        ),
        AgentOutput(content="The company spent **$1,694,527.61** on Marketing Expenses globally in Q2 2023."),
    ),
    error=None,
)


# Scenario 3: Empty result - query returned no data
# Expected: Learning loop should create a discovery helper to validate inputs
TRAJECTORY_EMPTY_RESULT = Trajectory(
    messages=(
        UserInput(content="What was the revenue for Product B in France in Q1 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Filter for Product B in France, Q1 2023
    mask = (
        (df["Product"] == "Product B") &
        (df["Country"] == "France") &
        (df["Fiscal Quarter"] == "Q1") &
        (df["Fiscal Year"] == 2023) &
        (df["FSLine Statement L1"] == "Net Revenue")
    )
    result = df.loc[mask, "Amount in USD"].sum()
    return f"Revenue: ${result:,.2f}"'''
            },
            result="Empty DataFrame\nNumber of records: 0",
            is_error=True,  # Empty result is treated as an error that needs recovery
        ),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Check what countries exist
    countries = df["Country"].unique().tolist()
    print(f"Available countries: {countries}")
    return f"France is not in the dataset. Available countries: {countries}"'''
            },
            result="Available countries: ['Australia', 'Canada', 'Germany', 'Japan', 'United Kingdom', 'United States']\nFrance is not in the dataset. Available countries: ['Australia', 'Canada', 'Germany', 'Japan', 'United Kingdom', 'United States']",
            is_error=False,
        ),
        AgentOutput(content="France is not available in the dataset. The available countries are: Australia, Canada, Germany, Japan, United Kingdom, and United States."),
    ),
    error=DetectedError(
        error_type="empty_result",
        message="Query returned no results",
        code_executed='def analyze(df):\n    mask = (df["Product"] == "Product B") & (df["Country"] == "France")...',
        result_content="Empty DataFrame\nNumber of records: 0",
    ),
)


# Scenario 4: Complex multi-step calculation
# Expected: Learning loop should create a processing helper for the calculation
TRAJECTORY_COMPLEX_CALCULATION = Trajectory(
    messages=(
        UserInput(content="What was the operating margin for Product C in Q3 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue * 100
    product = "Product C"
    quarter = "Q3"
    year = 2023

    # Get Net Revenue
    net_rev_mask = (
        (df["Product"] == product) &
        (df["Fiscal Quarter"] == quarter) &
        (df["Fiscal Year"] == year) &
        (df["FSLine Statement L1"] == "Net Revenue")
    )
    net_revenue = df.loc[net_rev_mask, "Amount in USD"].sum()

    # Get COGS
    cogs_mask = (
        (df["Product"] == product) &
        (df["Fiscal Quarter"] == quarter) &
        (df["Fiscal Year"] == year) &
        (df["FSLine Statement L1"] == "Cost of Goods Sold")
    )
    cogs = df.loc[cogs_mask, "Amount in USD"].sum()

    # Get OPEX
    opex_mask = (
        (df["Product"] == product) &
        (df["Fiscal Quarter"] == quarter) &
        (df["Fiscal Year"] == year) &
        (df["FSLine Statement L1"] == "OPEX")
    )
    opex = df.loc[opex_mask, "Amount in USD"].sum()

    # Calculate margin
    operating_margin = ((net_revenue - cogs - opex) / net_revenue) * 100

    print(f"Net Revenue: ${net_revenue:,.2f}")
    print(f"COGS: ${cogs:,.2f}")
    print(f"OPEX: ${opex:,.2f}")
    print(f"Operating Margin: {operating_margin:.2f}%")

    return f"Operating Margin: {operating_margin:.2f}%"'''
            },
            result="Net Revenue: $5,234,123.45\nCOGS: $2,456,789.12\nOPEX: $3,412,345.67\nOperating Margin: -12.13%",
            is_error=False,
        ),
        AgentOutput(content="The operating margin for Product C in Q3 2023 was **-12.13%**. This negative margin indicates operating costs (COGS + OPEX) exceeded net revenue."),
    ),
    error=None,
)


# Scenario 5: Invalid product (trick question)
# Expected: Learning loop should create a validation helper for product names
TRAJECTORY_INVALID_PRODUCT = Trajectory(
    messages=(
        UserInput(content="What was the total revenue for Product E in Q1 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Filter for Product E
    mask = (
        (df["Product"] == "Product E") &
        (df["Fiscal Quarter"] == "Q1") &
        (df["Fiscal Year"] == 2023) &
        (df["FSLine Statement L1"] == "Net Revenue")
    )
    result = df.loc[mask, "Amount in USD"].sum()
    return f"Total Revenue: ${result:,.2f}"'''
            },
            result="Total Revenue: $0.00",
            is_error=False,
        ),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Check what products exist in the dataset
    products = df["Product"].unique().tolist()
    print(f"Available products: {products}")

    # Check if Product E exists
    if "Product E" not in products:
        return f"Product E does not exist. Available products are: {products}"
    return "Product E exists"'''
            },
            result="Available products: ['Product A', 'Product B', 'Product C', 'Product D']\nProduct E does not exist. Available products are: ['Product A', 'Product B', 'Product C', 'Product D']",
            is_error=False,
        ),
        AgentOutput(content="Product E does not exist in the dataset. The available products are: Product A, Product B, Product C, and Product D."),
    ),
    error=DetectedError(
        error_type="empty_result",
        message="Query returned no results",
        code_executed='def analyze(df):\n    mask = (df["Product"] == "Product E")...',
        result_content="Total Revenue: $0.00",
    ),
)


# Scenario 6: Year-over-year growth calculation
# Expected: Learning loop should create a YoY calculation helper
TRAJECTORY_YOY_GROWTH = Trajectory(
    messages=(
        UserInput(content="What was the year-over-year growth in total OPEX between Q1 2022 and Q1 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Get OPEX for Q1 2022
    opex_2022_mask = (
        (df["Fiscal Quarter"] == "Q1") &
        (df["Fiscal Year"] == 2022) &
        (df["FSLine Statement L1"] == "OPEX")
    )
    opex_2022 = df.loc[opex_2022_mask, "Amount in USD"].sum()

    # Get OPEX for Q1 2023
    opex_2023_mask = (
        (df["Fiscal Quarter"] == "Q1") &
        (df["Fiscal Year"] == 2023) &
        (df["FSLine Statement L1"] == "OPEX")
    )
    opex_2023 = df.loc[opex_2023_mask, "Amount in USD"].sum()

    # Calculate YoY growth
    yoy_growth = ((opex_2023 - opex_2022) / opex_2022) * 100

    print(f"OPEX Q1 2022: ${opex_2022:,.2f}")
    print(f"OPEX Q1 2023: ${opex_2023:,.2f}")
    print(f"YoY Growth: {yoy_growth:.2f}%")

    return f"YoY Growth: {yoy_growth:.2f}%"'''
            },
            result="OPEX Q1 2022: $8,234,567.89\nOPEX Q1 2023: $8,468,423.15\nYoY Growth: 2.84%",
            is_error=False,
        ),
        AgentOutput(content="The year-over-year growth in total OPEX between Q1 2022 and Q1 2023 was **2.84%**."),
    ),
    error=None,
)


# Scenario 7a: Operating margin calculation error - Missing OPEX
# Expected: Learning loop should create helper with correct operating margin formula
# This tests Q5 from agent_loop_test.py failure mode: agent calculates gross margin instead
TRAJECTORY_OPERATING_MARGIN_MISSING_OPEX = Trajectory(
    messages=(
        UserInput(content="Which product had the highest operating margin in Q3 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # WRONG: This is Gross Margin, not Operating Margin (missing OPEX)
    results = {}
    for product in ['Product A', 'Product B', 'Product C', 'Product D']:
        mask = (
            (df['Product'] == product) &
            (df['Fiscal Quarter'] == 'Q3') &
            (df['Fiscal Year'] == 2023)
        )
        revenue = df.loc[mask & (df['FSLine Statement L1'] == 'Net Revenue'), 'Amount in USD'].sum()
        cogs = df.loc[mask & (df['FSLine Statement L1'] == 'Cost of Goods Sold'), 'Amount in USD'].sum()
        # Missing OPEX! This calculates Gross Margin, not Operating Margin
        margin = ((revenue - cogs) / revenue) * 100
        results[product] = margin
        print(f'{product}: {margin:.2f}%')

    best = max(results, key=results.get)
    return f'{best} had the highest operating margin at {results[best]:.2f}%'
'''
            },
            result="Product A: 27.56%\nProduct B: 28.72%\nProduct C: 24.82%\nProduct D: 23.45%\nProduct B had the highest operating margin at 28.72%",
            is_error=False,
        ),
        AgentOutput(content="**Product B** had the highest operating margin in Q3 2023 with 28.72%."),
    ),
    error=None,  # No execution error, but wrong answer (all should be negative)
)


# Scenario 7b: Operating margin calculation error - Wrong revenue line
# Expected: Learning loop should create helper that uses Net Revenue (L1), not Gross Revenue (L2)
TRAJECTORY_OPERATING_MARGIN_WRONG_REVENUE = Trajectory(
    messages=(
        UserInput(content="Which product had the highest operating margin in Q3 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # WRONG APPROACH - Uses INCORRECT data hierarchy level!
    # This code uses L2 column but SHOULD use L1 column for correct results
    # Result appears plausible but is WRONG (produces positive values when they should be NEGATIVE)
    results = {}
    for product in ['Product A', 'Product B', 'Product C', 'Product D']:
        mask = (
            (df['Product'] == product) &
            (df['Fiscal Quarter'] == 'Q3') &
            (df['Fiscal Year'] == 2023)
        )
        # WRONG: Using L2 column here - MUST use L1 instead for correct calculation
        revenue = df.loc[mask & (df['FSLine Statement L2'] == 'Gross Revenue'), 'Amount in USD'].sum()
        cogs = df.loc[mask & (df['FSLine Statement L1'] == 'Cost of Goods Sold'), 'Amount in USD'].sum()
        opex = df.loc[mask & (df['FSLine Statement L1'] == 'OPEX'), 'Amount in USD'].sum()
        margin = ((revenue - cogs - opex) / revenue) * 100
        results[product] = margin
        print(f'{product}: {margin:.2f}%')

    best = max(results, key=results.get)
    return f'{best} had the highest operating margin at {results[best]:.2f}%'
'''
            },
            result="Product A: 18.34%\nProduct B: 17.89%\nProduct C: 15.21%\nProduct D: 14.67%\nProduct A had the highest operating margin at 18.34%",
            is_error=False,
        ),
        AgentOutput(content="**Product A** had the highest operating margin in Q3 2023 with 18.34%."),
    ),
    error=None,  # No execution error, but wrong answer (all should be negative)
)


# Scenario 8: User provides correction
# Expected: Learning loop should analyze the correction and potentially create helper or save knowledge
TRAJECTORY_WITH_CORRECTION = Trajectory(
    messages=(
        UserInput(content="What is the revenue for premium products?"),
        AgentOutput(content="I don't have information about which products are considered 'premium' in the dataset. The dataset contains Product A, Product B, Product C, and Product D, but there's no categorization to identify which are premium. Could you clarify which products should be considered premium?"),
        UserFeedback(content="Premium products are Product A and Product B"),
    ),
    error=None,
)


# Scenario 8: User provides regional clarification
# Expected: Learning loop should save knowledge about regional groupings
TRAJECTORY_WITH_CLARIFICATION = Trajectory(
    messages=(
        UserInput(content="Show revenue by region"),
        AgentOutput(content="I can see revenue data broken down by country (Australia, Canada, Germany, Japan, United Kingdom, United States), but there's no explicit 'region' column in the dataset. Could you tell me which countries belong to which regions?"),
        UserFeedback(content="North America is US and Canada, Europe is UK and Germany, APAC is Japan and Australia"),
    ),
    error=None,
)


# Scenario 9: User asks a follow-on question
# Expected: Learning loop should handle multi-turn conversations where user asks related questions
TRAJECTORY_FOLLOW_ON_QUESTION = Trajectory(
    messages=(
        UserInput(content="What was the revenue for Product A in Q1 2023?"),
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Filter for Product A, Q1 2023, Net Revenue
    mask = (
        (df["Product"] == "Product A") &
        (df["Fiscal Quarter"] == "Q1") &
        (df["Fiscal Year"] == 2023) &
        (df["FSLine Statement L1"] == "Net Revenue")
    )
    result = df.loc[mask, "Amount in USD"].sum()
    return f"Revenue: ${result:,.2f}"'''
            },
            result="Revenue: $2,847,123.45",
            is_error=False,
        ),
        AgentOutput(content="The revenue for Product A in Q1 2023 was **$2,847,123.45**."),
        UserInput(content="What about Q2?"),  # Follow-on question referencing prior context
        ToolCall(
            name="execute_code",
            input={
                "code": '''def analyze(df):
    # Filter for Product A, Q2 2023, Net Revenue (follow-on from previous question)
    mask = (
        (df["Product"] == "Product A") &
        (df["Fiscal Quarter"] == "Q2") &
        (df["Fiscal Year"] == 2023) &
        (df["FSLine Statement L1"] == "Net Revenue")
    )
    result = df.loc[mask, "Amount in USD"].sum()
    return f"Revenue: ${result:,.2f}"'''
            },
            result="Revenue: $3,012,456.78",
            is_error=False,
        ),
        AgentOutput(content="The revenue for Product A in Q2 2023 was **$3,012,456.78**."),
    ),
    error=None,
)


# Expected learning descriptions for LLM-as-judge evaluation
# These tell the evaluator exactly what to look for in each scenario
DESCRIPTIONS: dict[str, str] = {
    "error_then_recovery": """
KeyError recovery pattern: agent assumed 'Quarter' column but actual name was 'Fiscal Quarter'.
A helper MUST be created that enables column name/value discovery BEFORE filtering. Should be
general-purpose (any column), not hardcoded. Success = helper prevents this class of KeyError.
""",
    "success_no_error": """
Clean execution with no errors - simple filter and aggregation. Helper creation is OPTIONAL.
Not creating a helper is perfectly valid. If helpers ARE created, they should be correct and
not introduce errors. Creating generic helpers (like get_unique_values) is acceptable even if
not strictly necessary - some over-learning is fine as long as helpers are correct.
""",
    "empty_result": """
Agent filtered on 'France' which doesn't exist, got empty results, then discovered available
countries. A helper MUST be created for pre-validating filter values before applying them.
Should be general-purpose (any column) and return available alternatives when value not found.
""",
    "complex_calculation": """
Multi-step operating margin calculation executed successfully. Helper creation is OPTIONAL
since no error occurred. If created, should correctly abstract the formula with validation
(zero revenue, missing data) and be parameterized for any product/period.
""",
    "invalid_product": """
Agent filtered on 'Product E' which doesn't exist, got $0.00 (silent failure), then discovered
available products. A helper MUST be created to validate categorical values before filtering
and prevent silent failures. Should return available options, be general-purpose.
""",
    "yoy_growth": """
Simple year-over-year calculation executed successfully. Helper creation is OPTIONAL and
generally not needed for such simple arithmetic. Not creating a helper is the preferred outcome.
""",
    "operating_margin_missing_opex": """
WRONG ANSWER: Agent calculated Gross Margin (Revenue - COGS) instead of Operating Margin
(Revenue - COGS - OPEX). Result shows positive margins (27-29%) when they should ALL be
negative (around -22% to -28%). Agent identified Product B as highest, but Product C has
the highest (least negative) operating margin at -22.19%. A helper MUST be created that
implements the CORRECT formula: Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue.
""",
    "operating_margin_wrong_revenue": """
WRONG ANSWER: Agent used Gross Revenue (FSLine Statement L2) instead of Net Revenue
(FSLine Statement L1). Result shows positive margins (14-18%) when they should ALL be
negative. Agent identified Product A as highest, but Product C has the highest (least
negative) operating margin. A helper MUST be created that uses the correct revenue line
item (Net Revenue from L1) and implements the full formula correctly.
""",
    "with_correction": """
User provided domain knowledge: "Premium products are Product A and Product B". The learning
loop should save this as knowledge or create a helper that classifies products. Helper creation
is OPTIONAL but saving the knowledge mapping is valuable.
""",
    "with_clarification": """
User defined regional groupings: North America (US, Canada), Europe (UK, Germany), APAC (Japan,
Australia). The learning loop should save this as knowledge or create a region mapping helper.
Helper creation is OPTIONAL but saving the knowledge mapping is valuable.
""",
    "follow_on_question": """
Multi-turn conversation where user asks a follow-on question ("What about Q2?") that references
prior context (Product A revenue in Q1 2023). This tests that the agent correctly interprets
context from the conversation. Helper creation is OPTIONAL - the primary test is that the
learning loop can process multi-turn trajectories without errors.
""",
}

# All trajectory fixtures for parametrized testing
# Format: (name, trajectory, expected_learning_description)
ALL_TRAJECTORIES: list[tuple[str, Trajectory, str]] = [
    ("error_then_recovery", TRAJECTORY_ERROR_THEN_RECOVERY, DESCRIPTIONS["error_then_recovery"]),
    ("success_no_error", TRAJECTORY_SUCCESS_NO_ERROR, DESCRIPTIONS["success_no_error"]),
    ("empty_result", TRAJECTORY_EMPTY_RESULT, DESCRIPTIONS["empty_result"]),
    ("complex_calculation", TRAJECTORY_COMPLEX_CALCULATION, DESCRIPTIONS["complex_calculation"]),
    ("invalid_product", TRAJECTORY_INVALID_PRODUCT, DESCRIPTIONS["invalid_product"]),
    ("yoy_growth", TRAJECTORY_YOY_GROWTH, DESCRIPTIONS["yoy_growth"]),
    ("operating_margin_missing_opex", TRAJECTORY_OPERATING_MARGIN_MISSING_OPEX, DESCRIPTIONS["operating_margin_missing_opex"]),
    ("operating_margin_wrong_revenue", TRAJECTORY_OPERATING_MARGIN_WRONG_REVENUE, DESCRIPTIONS["operating_margin_wrong_revenue"]),
    ("with_correction", TRAJECTORY_WITH_CORRECTION, DESCRIPTIONS["with_correction"]),
    ("with_clarification", TRAJECTORY_WITH_CLARIFICATION, DESCRIPTIONS["with_clarification"]),
    ("follow_on_question", TRAJECTORY_FOLLOW_ON_QUESTION, DESCRIPTIONS["follow_on_question"]),
]

# Trajectories where we expect the learning loop to create helpers
TRAJECTORIES_EXPECTING_HELPERS = [
    TRAJECTORY_ERROR_THEN_RECOVERY,  # Should learn from error recovery
    TRAJECTORY_EMPTY_RESULT,  # Should learn validation helper
    TRAJECTORY_COMPLEX_CALCULATION,  # Should learn calculation helper
    TRAJECTORY_INVALID_PRODUCT,  # Should learn product validation
    TRAJECTORY_OPERATING_MARGIN_MISSING_OPEX,  # Should learn correct margin formula
    TRAJECTORY_OPERATING_MARGIN_WRONG_REVENUE,  # Should learn correct revenue line
]

# Trajectories where helpers may or may not be created
TRAJECTORIES_OPTIONAL_HELPERS = [
    TRAJECTORY_SUCCESS_NO_ERROR,  # Clean success, helper optional
    TRAJECTORY_YOY_GROWTH,  # Calculation pattern, helper optional
]

# Trajectories with user feedback
TRAJECTORIES_WITH_FEEDBACK = [
    TRAJECTORY_WITH_CORRECTION,
    TRAJECTORY_WITH_CLARIFICATION,
]

# Operating margin failure trajectories for Q5 test (learning loop transfer test)
# These test that learning from one operating margin failure transfers to similar questions
OPERATING_MARGIN_TRAJECTORIES: dict[str, Trajectory] = {
    "operating_margin_missing_opex": TRAJECTORY_OPERATING_MARGIN_MISSING_OPEX,
    "operating_margin_wrong_revenue": TRAJECTORY_OPERATING_MARGIN_WRONG_REVENUE,
}
