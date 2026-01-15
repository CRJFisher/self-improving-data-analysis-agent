# Task 03: Data Analysis Engine

## Objective

Build the NL-to-code-to-results pipeline for analyzing CSV data with pandas.

## Deliverables

### 3.1 Schema Introspection

Provide the agent with data context:

```python
def get_data_schema(df: pd.DataFrame) -> dict:
    """Return schema info for LLM context"""
    return {
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "sample_rows": df.head(3).to_dict(),
        "unique_values": {
            col: df[col].unique().tolist()[:10]
            for col in categorical_columns
        },
        "row_count": len(df)
    }
```

### 3.2 Code Generation

Agent generates pandas code based on:

- User question
- Data schema
- Previously learned improvements (Task 06)

**System Prompt Components:**

1. Data schema context
2. Available pandas operations
3. Output format requirements
4. Known pitfalls/validations from improvements

### 3.3 Code Templates (for common patterns)

```python
# Filtering template
df[(df['Product'] == 'Product A') &
   (df['Fiscal Quarter'] == 'Q1') &
   (df['Fiscal Year'] == 2020)]

# Aggregation template
df.groupby(['Product'])['Amount in USD'].sum()

# YoY comparison template
current = df[df['Fiscal Year'] == 2023]['Amount in USD'].sum()
previous = df[df['Fiscal Year'] == 2022]['Amount in USD'].sum()
growth = (current - previous) / previous * 100
```

### 3.4 Result Formatting

- Numeric formatting (currency, percentages)
- Table output for multi-row results
- Explanation of calculation

## Verification Steps

1. [ ] Schema extraction works for sample CSV
2. [ ] Agent generates valid pandas code
3. [ ] Basic queries return correct results
4. [ ] Complex aggregations work
5. [ ] Results are properly formatted

## Test Cases (from task document)

### Basic

- "What was the Gross Revenue for Product A in the United States in Q1 2020?"
- Expected: Single number, properly filtered

### Intermediate

- "How much did the company spend on Marketing Expenses globally in Q2 2023?"
- Expected: Sum across all countries

### Edge Cases

- "What was the total revenue for Product E in Q1 2023?"
- Expected: "Product E does not exist"

## Acceptance Criteria

- Accurate code generation for basic to intermediate queries
- Proper handling of financial data nuances (negatives for returns/refunds)
- Clear result formatting
- Error messages for invalid queries
