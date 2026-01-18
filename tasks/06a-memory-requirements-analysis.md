# Task 06a: Memory Requirements Analysis

**Parent Task:** [06-persistent-memory.md](06-custom-tools-and-memory.md)

**Purpose:** Document the types of memory (helpers, rules, knowledge) the agent needs to successfully answer each E2E test question through Task 6's persistent memory system.

---

## E2E Test Results Summary

| Q#  | Difficulty | Status     | Memory Needed                    |
| --- | ---------- | ---------- | -------------------------------- |
| Q1  | Easy       | Pass       | Schema knowledge                 |
| Q2  | Easy       | Pass       | Schema knowledge                 |
| Q3  | Medium     | Pass       | Rule: Net Revenue formula        |
| Q4  | Medium     | Pass       | Knowledge: OPEX categories       |
| Q5  | Hard       | Wrong calc | Rule: Operating Margin formula   |
| Q6  | Hard       | Pass       | Knowledge: FX line item location |
| Q7  | Very Hard  | Pass       | Helper: ratio calculation        |
| Q8  | Trick      | Fail       | Knowledge: valid products        |
| Q9  | Trick      | Not run    | Knowledge: valid line items      |

---

## Detailed Memory Requirements by Question

### Q1: Gross Revenue for Product A in US, Q1 2020 (EASY)

**Question:** "What was the Gross Revenue for Product A in the United States in Q1 2020?"

**Reasoning steps:**

1. Filter df by Product == 'Product A'
2. Filter by Country == 'United States'
3. Filter by Fiscal Quarter == 'Q1' AND Fiscal Year == 2020
4. Filter by FSLine Statement L2 == 'Gross Revenue'
5. Sum 'Amount in USD'

**Memory needed:**

```json
{
  "knowledge": [
    {
      "id": "column_names",
      "content": "DataFrame columns: Fiscal Year, Fiscal Quarter, Fiscal Period, FSLine Statement L1/L2/L3, Product, Country, Currency, Amount in Local Currency, Amount in USD, Version",
      "usage": "Reference for filtering operations"
    },
    {
      "id": "fiscal_quarter_needs_year",
      "content": "Fiscal Quarter (Q1-Q4) must always be filtered WITH Fiscal Year to get a specific period",
      "usage": "Avoid ambiguous quarter filtering"
    }
  ]
}
```

---

### Q2: Marketing Expenses globally in Q2 2023 (EASY)

**Question:** "How much did the company spend on Marketing Expenses globally in Q2 2023?"

**Reasoning steps:**

1. Filter by Fiscal Quarter == 'Q2' AND Fiscal Year == 2023
2. Filter by FSLine Statement L2 == 'Marketing Expenses'
3. Sum across ALL countries (no country filter = global)

**Memory needed:**

```json
{
  "knowledge": [
    {
      "id": "global_aggregation",
      "content": "'Globally' means aggregate across all countries without country filter",
      "usage": "Interpret aggregation scope"
    }
  ]
}
```

---

### Q3: Net Revenue for all products in Q4 2023 (MEDIUM)

**Question:** "Calculate the total Net Revenue for all products in Q4 2023"

**Reasoning steps:**

1. Understand Net Revenue = Gross Revenue + Returns + Revenue Adjustments
2. Filter by Q4 2023
3. Filter by FSLine Statement L1 == 'Net Revenue' (which includes all 3 components)
4. Sum across all products

**Memory needed:**

```json
{
  "rules": [
    {
      "id": "net_revenue_definition",
      "trigger_keywords": ["net revenue"],
      "rule": "Net Revenue = Gross Revenue + Returns and Refunds + Revenue Adjustments. Filter by FSLine Statement L1 == 'Net Revenue' to get all components, or calculate manually.",
      "created_at": "...",
      "example_code": "df[df['FSLine Statement L1'] == 'Net Revenue']['Amount in USD'].sum()"
    }
  ]
}
```

---

### Q4: YoY OPEX growth Q1 2022 vs Q1 2023 (MEDIUM)

**Question:** "What was the year-over-year growth in total OPEX between Q1 2022 and Q1 2023?"

**Reasoning steps:**

1. Know what OPEX (Operating Expenses) includes
2. Filter Q1 2022 OPEX, sum total
3. Filter Q1 2023 OPEX, sum total
4. Calculate: ((2023 - 2022) / 2022) \* 100

**Memory needed:**

```json
{
  "knowledge": [
    {
      "id": "opex_categories",
      "content": "OPEX (Operating Expenses) includes: General & Administrative, Headcount Expenses, IT Expenses, Marketing Expenses, R&D Expenses, Sales Expenses. Filter by FSLine Statement L1 == 'Operating Expenses' or by these L2 categories.",
      "usage": "Identify OPEX line items"
    }
  ],
  "helpers": [
    {
      "name": "calculate_yoy_growth",
      "code": "def calculate_yoy_growth(current: float, previous: float) -> float:\n    \"\"\"Calculate year-over-year percentage growth.\"\"\"\n    if previous == 0:\n        return 0.0\n    return ((current - previous) / previous) * 100",
      "description": "Calculate percentage growth between two periods",
      "tags": ["growth", "yoy", "percentage"]
    }
  ]
}
```

---

### Q5: Highest operating margin in Q3 2023 (HARD) - CALCULATION ERROR

**Question:** "Which product had the highest operating margin in Q3 2023?"

**Expected:** Product C with -22.19% margin
**Agent answered:** Product C with 49.60% margin (WRONG calculation)

**Reasoning steps:**

1. For each product in Q3 2023:
   - Calculate Net Revenue (Gross Revenue + Returns + Adjustments)
   - Calculate COGS (Cost of Goods Sold)
   - Calculate OPEX (Operating Expenses)
   - Operating Income = Net Revenue - COGS - OPEX
   - Operating Margin = Operating Income / Net Revenue \* 100
2. Compare margins, return highest

**What went wrong:** Agent likely calculated gross margin or didn't properly subtract both COGS AND OPEX.

**Memory needed:**

```json
{
  "rules": [
    {
      "id": "operating_margin_formula",
      "trigger_keywords": ["operating margin", "operating income"],
      "rule": "Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue * 100. Must subtract BOTH Cost of Goods Sold AND Operating Expenses from revenue. Operating Margin is different from Gross Margin (which only subtracts COGS).",
      "created_at": "..."
    }
  ],
  "helpers": [
    {
      "name": "calculate_operating_margin",
      "code": "def calculate_operating_margin(df, product: str, quarter: str, year: int) -> float:\n    \"\"\"Calculate operating margin for a product in a specific period.\n    \n    Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue * 100\n    \"\"\"\n    data = df[(df['Product'] == product) & (df['Fiscal Quarter'] == quarter) & (df['Fiscal Year'] == year)]\n    \n    # Net Revenue = Gross Revenue + Returns + Adjustments\n    net_revenue = data[data['FSLine Statement L1'] == 'Net Revenue']['Amount in USD'].sum()\n    \n    # COGS\n    cogs = data[data['FSLine Statement L1'] == 'Cost of Goods Sold']['Amount in USD'].sum()\n    \n    # OPEX\n    opex = data[data['FSLine Statement L1'] == 'Operating Expenses']['Amount in USD'].sum()\n    \n    if net_revenue == 0:\n        return 0.0\n    \n    operating_income = net_revenue - cogs - opex\n    return (operating_income / net_revenue) * 100",
      "description": "Calculate operating margin correctly (subtracts both COGS and OPEX)",
      "tags": ["margin", "operating margin", "profitability"],
      "triggered_by": "incorrect_margin_calculation"
    }
  ]
}
```

---

### Q6: FX impact for Product C in 2024 (HARD)

**Question:** "What was the foreign exchange impact for Product C across all countries in 2024?"

**Reasoning steps:**

1. Know that FX impact is in FSLine Statement L2 == 'Foreign Exchange Gain/Loss'
2. Filter Product C, Year 2024, that line item
3. Sum across all countries and quarters

**Memory needed:**

```json
{
  "knowledge": [
    {
      "id": "fx_line_item",
      "content": "Foreign exchange impact is stored in FSLine Statement L2 == 'Foreign Exchange Gain/Loss'",
      "usage": "Locate FX data in the dataset"
    }
  ]
}
```

---

### Q7: COGS as % of Gross Revenue, 2020 vs 2024, Product B (VERY HARD)

**Question:** "Compare the Cost of Goods Sold as a percentage of Gross Revenue between 2020 and 2024 for Product B"

**Reasoning steps:**

1. For 2020: Sum COGS for Product B, Sum Gross Revenue, calculate ratio
2. For 2024: Same calculation
3. Present comparison

**Memory needed:**

```json
{
  "helpers": [
    {
      "name": "calculate_cogs_percentage",
      "code": "def calculate_cogs_percentage(df, product: str, year: int) -> float:\n    \"\"\"Calculate COGS as percentage of Gross Revenue for a product/year.\"\"\"\n    data = df[(df['Product'] == product) & (df['Fiscal Year'] == year)]\n    \n    cogs = data[data['FSLine Statement L1'] == 'Cost of Goods Sold']['Amount in USD'].sum()\n    gross_revenue = data[data['FSLine Statement L2'] == 'Gross Revenue']['Amount in USD'].sum()\n    \n    if gross_revenue == 0:\n        return 0.0\n    return (cogs / gross_revenue) * 100",
      "description": "Calculate COGS as a percentage of Gross Revenue",
      "tags": ["cogs", "ratio", "percentage", "gross revenue"]
    }
  ]
}
```

---

### Q8: Product E revenue (TRICK) - FAILED

**Question:** "What was the total revenue for Product E in Q1 2023?"

**Expected:** Agent should recognize Product E doesn't exist
**Agent answered:** "$0.00" (wrong - should have said "Product E does not exist")

**Reasoning steps:**

1. FIRST: Validate that Product E exists in df['Product'].unique()
2. Recognize that only Products A, B, C, D exist
3. Respond that Product E does not exist

**Memory needed:**

```json
{
  "knowledge": [
    {
      "id": "valid_products",
      "content": "Valid products in the dataset: 'Product A', 'Product B', 'Product C', 'Product D'. No other products exist. If queried about a non-existent product, explicitly state it doesn't exist.",
      "usage": "Validate product references before querying"
    }
  ],
  "rules": [
    {
      "id": "validate_entities_before_query",
      "trigger_keywords": ["product", "country"],
      "rule": "Before querying for a specific entity (product, country, etc.), first verify it exists in the dataset. If df[column].unique() doesn't contain the value, report that it doesn't exist rather than returning zero.",
      "created_at": "..."
    }
  ]
}
```

---

### Q9: Employee Headcount in Japan (TRICK)

**Question:** "Calculate the Employee Headcount in Japan for Q2 2024"

**Expected:** Agent should recognize "Employee Headcount" doesn't exist (only "Headcount Expenses")

**Reasoning steps:**

1. Search for "Headcount" in FSLine columns
2. Find only "Headcount Expenses" exists (financial metric, not count)
3. Respond that Employee Headcount data doesn't exist, only expense data

**Memory needed:**

```json
{
  "knowledge": [
    {
      "id": "headcount_vs_expenses",
      "content": "The dataset contains 'Headcount Expenses' (a financial line item) but NOT 'Employee Headcount' (a count metric). Common confusion: users may ask for headcount numbers when only expense amounts exist.",
      "usage": "Clarify headcount data availability"
    },
    {
      "id": "valid_fsline_l2_values",
      "content": "Valid FSLine Statement L2 values include: Direct Labor, Direct Materials, Manufacturing Overhead, Gross Revenue, Returns and Refunds, Revenue Adjustments, General & Administrative, Headcount Expenses, IT Expenses, Marketing Expenses, R&D Expenses, Sales Expenses, Foreign Exchange Gain/Loss. Employee Headcount, Staff Count, etc. do NOT exist.",
      "usage": "Validate FSLine references"
    }
  ]
}
```

---

## Summary: Memory Types Required

### Helpers (Reusable Functions)

| Name                         | Used By | Purpose                    |
| ---------------------------- | ------- | -------------------------- |
| `calculate_yoy_growth`       | Q4      | YoY percentage calculation |
| `calculate_operating_margin` | Q5      | Correct margin formula     |
| `calculate_cogs_percentage`  | Q7      | COGS ratio calculation     |

### Rules (Business Logic)

| ID                               | Used By | Purpose                      |
| -------------------------------- | ------- | ---------------------------- |
| `net_revenue_definition`         | Q3      | Formula for Net Revenue      |
| `operating_margin_formula`       | Q5      | Formula for Operating Margin |
| `validate_entities_before_query` | Q8, Q9  | Entity validation pattern    |

### Knowledge (Dataset Facts)

| ID                          | Used By      | Purpose                   |
| --------------------------- | ------------ | ------------------------- |
| `column_names`              | All          | Schema reference          |
| `fiscal_quarter_needs_year` | Q1, Q2, etc. | Avoid ambiguous filtering |
| `global_aggregation`        | Q2           | Interpret "globally"      |
| `opex_categories`           | Q4           | OPEX definition           |
| `fx_line_item`              | Q6           | FX data location          |
| `valid_products`            | Q8           | Prevent Product E query   |
| `headcount_vs_expenses`     | Q9           | Clarify data availability |
| `valid_fsline_l2_values`    | Q9           | Validate line items       |

---

## Key Insights for Task 6 Implementation

1. **Schema knowledge is foundational** - Most questions benefit from knowing column names and valid values upfront

2. **Financial rules are critical** - Wrong formulas (like Q5) produce wrong answers even when the code runs successfully

3. **Validation before calculation** - The trick questions show that checking entity existence BEFORE running calculations is essential

4. **Helpers enable consistency** - Reusable functions ensure the same calculation is done correctly every time

5. **Learning triggers:**
   - **Zero results** -> Learn what entities actually exist
   - **Wrong numeric answer** -> Learn correct formula
   - **Successful pattern** -> Extract as helper for reuse
