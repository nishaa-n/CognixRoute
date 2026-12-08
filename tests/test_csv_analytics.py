"""Regression tests for schema-aware CSV analytics.

These tests do not call a model or the network. They cover the failure modes
that produced unrelated aggregates: top-N grouping, highest-by-group, filters,
date aggregation, missing values, clarification and multi-column measures.
"""

import os

import pytest

from backend.app import tools

STATES = """State,Sales,Category,Region,Order Date,Customer ID
California,100,Technology,West,2023-01-01,C1
California,50,Technology,West,2023-01-02,C2
New York,120,Furniture,East,2023-01-03,C1
Texas,90,Office Supplies,Central,2023-01-04,C3
Washington,80,Technology,West,2023-01-05,C2
Pennsylvania,70,Furniture,East,2023-01-06,C4
"""

DEPARTMENTS = """department,budget,employees,date
Engineering,120000,40,2024-01-15
Sales,80000,25,2024-01-20
Marketing,60000,15,2024-02-10
Engineering,90000,35,2024-02-15
Sales,70000,20,2024-03-05
"""

PRODUCTS = """Product,Category,Price,Quantity,Discount
Widget,A,10,100,0.1
Gadget,A,20,50,0.2
Thing,B,5,200,0
Widget,B,10,80,0.05
"""


def answer(question, text):
    result = tools.csv_answer(question, text)
    assert not result.get("clarification"), result.get("clarification")
    verification = tools.verify_csv(result, text)
    assert verification["passed"], verification["errors"]
    return result


def test_top_five_states_uses_grouped_totals_not_global_total():
    result = answer("Identify the top five states based on total sales", STATES)
    top = result["facts"]["top_n"]
    assert [(g["label"], g["value"]) for g in top] == [
        ("California", 150),
        ("New York", 120),
        ("Texas", 90),
        ("Washington", 80),
        ("Pennsylvania", 70),
    ]
    chart = result["charts"][0]
    assert chart["type"] == "horizontal_bar"
    assert [point["name"] for point in chart["data"]] == [
        "California", "New York", "Texas", "Washington", "Pennsylvania",
    ]


def test_highest_state_uses_group_total_not_single_row_maximum():
    result = answer("Which state generates the highest total sales?", STATES)
    assert result["facts"]["max_label"] == "California"
    assert result["facts"]["max"] == 150
    assert result["charts"][0]["type"] == "bar"
    assert result["charts"][0]["data"] == [{"name": "California", "value": 150.0}]


def test_lowest_state_uses_group_total():
    result = answer("Which state has the lowest total sales?", STATES)
    assert result["facts"]["min_label"] == "Pennsylvania"
    assert result["facts"]["min"] == 70


def test_scalar_operations_on_one_measure():
    total = answer("What is the total sales?", STATES)
    assert total["facts"]["total"] == 510
    mean = answer("What is the average sales?", STATES)
    assert mean["facts"]["average"] == pytest.approx(85.0)
    median = answer("What is the median sales?", STATES)
    assert median["facts"]["median"] == 85
    highest = answer("What is the highest sales?", STATES)
    assert highest["facts"]["max"] == 120
    lowest = answer("What is the lowest sales?", STATES)
    assert lowest["facts"]["min"] == 50
    rows = answer("How many rows are there?", STATES)
    assert rows["facts"]["rows"] == 6


def test_unique_counts():
    unique_states = answer("How many unique states are there?", STATES)
    assert unique_states["facts"]["unique_count"] == 5
    unique_customers = answer("How many unique customers are there?", STATES)
    assert unique_customers["facts"]["unique_count"] == 4
    unique_records = answer("How many unique records are there?", STATES)
    assert unique_records["facts"]["unique_count"] == 6


def test_filtered_scalar_does_not_group_by_filter_column():
    result = answer("What is the average sales where Region is West?", STATES)
    assert result["facts"]["average"] == pytest.approx(230 / 3)
    assert "groups" not in result["facts"]
    total = answer("What is the total sales in California?", STATES)
    assert total["facts"]["total"] == 150


def test_multiple_values_for_one_column_are_alternatives():
    result = answer("What is the total sales for California and New York?", STATES)
    assert result["facts"]["total"] == 270
    chart = answer("Compare total sales for California and New York by state", STATES)["charts"][0]
    assert {point["name"]: point["value"] for point in chart["data"]} == {
        "California": 150, "New York": 120,
    }


def test_filtered_percentage_is_share_of_overall_total():
    result = answer("What percentage of sales came from California?", STATES)
    assert result["facts"]["percentage"] == pytest.approx(150 / 510 * 100)
    assert not result["charts"]


def test_subcategory_does_not_also_group_by_parent_category():
    text = """Category,Sub-Category,Sales
Technology,Phones,100
Technology,Laptops,50
Furniture,Chairs,80
Furniture,Tables,60
"""
    result = answer("Which sub-category has the lowest total sales?", text)
    assert result["facts"]["min_label"] == "Laptops"
    assert [chart["x_label"] for chart in result["charts"]] == ["Sub-Category"]
    assert len(result["charts"]) == 1


def test_grouped_comparison_and_category_ranking():
    result = answer("Compare total sales by category and region", STATES)
    totals = result["facts"]["grouped_totals"]
    # Two plans share the last plan's facts; assert the charts instead.
    charts = {chart["x_label"]: chart for chart in result["charts"]}
    category = {p["name"]: p["value"] for p in charts["Category"]["data"]}
    region = {p["name"]: p["value"] for p in charts["Region"]["data"]}
    assert category == {"Technology": 230, "Furniture": 190, "Office Supplies": 90}
    assert region == {"West": 230, "East": 190, "Central": 90}
    assert totals


def test_percentage_contribution_uses_pie_chart():
    result = answer("What percentage contribution does each category make to sales?", STATES)
    chart = result["charts"][0]
    assert chart["type"] == "pie"
    percentages = {point["name"]: point["percent"] for point in chart["data"]}
    assert percentages["Technology"] == pytest.approx(230 / 510 * 100)


def test_date_aggregation_uses_line_chart():
    result = answer("Show monthly sales trend", STATES)
    chart = result["charts"][0]
    assert chart["type"] == "line"
    assert [point["name"] for point in chart["data"]] == ["2023-01"]


def test_missing_value_detection():
    text = "a,b\n1,\n2,3\n,4\n"
    result = answer("Which columns have missing values?", text)
    assert result["facts"]["missing"] == {"a": 1, "b": 1}


def test_missing_column_asks_for_clarification_instead_of_unrelated_aggregate():
    result = tools.csv_answer("What is the total profit?", STATES)
    assert result.get("clarification")
    assert "numeric column" in result["clarification"]


def test_unresolvable_operation_asks_for_clarification():
    result = tools.csv_answer("Tell me something interesting", STATES)
    assert result.get("clarification")
    assert not result["findings"]


def test_unseen_department_schema():
    result = answer("Which department has the highest total budget?", DEPARTMENTS)
    assert result["facts"]["max_label"] == "Engineering"
    assert result["facts"]["max"] == 210000
    mean = answer("What is the average budget by department?", DEPARTMENTS)
    assert mean["facts"]["grouped_totals"]["Engineering"] == 105000


def test_multi_column_expression_without_eval():
    result = answer("Calculate total revenue (price * quantity)", PRODUCTS)
    assert result["facts"]["total"] == 3800
    difference = answer("What is the difference between price and discount?", PRODUCTS)
    assert difference["facts"]["total"] == pytest.approx(44.65)


def test_chart_points_always_come_from_computed_results():
    result = answer("Identify the top three states based on total sales", STATES)
    chart = result["charts"][0]
    recomputed = tools.csv_answer("Identify the top three states based on total sales", STATES)
    expected = {g["label"]: g["value"] for g in recomputed["facts"]["top_n"]}
    for point in chart["data"]:
        assert point["value"] == expected[point["name"]]


TRAIN_CSV = "/Users/nisha/Downloads/train.csv"


@pytest.mark.skipif(not os.path.exists(TRAIN_CSV), reason="reference train.csv is not present")
def test_reference_train_csv_values():
    text = open(TRAIN_CSV, encoding="utf-8-sig").read()
    rows = answer("How many rows are there?", text)
    assert rows["facts"]["rows"] == 9800
    total = answer("What is the total sales?", text)
    assert total["facts"]["total"] == pytest.approx(2261536.7827, abs=1e-4)
    highest = answer("Which state generates the highest total sales?", text)
    assert highest["facts"]["max_label"] == "California"
    assert highest["facts"]["max"] == pytest.approx(446306.4635, abs=1e-4)
    top = answer("Identify the top five states based on total sales", text)
    assert [g["label"] for g in top["facts"]["top_n"]] == [
        "California", "New York", "Texas", "Washington", "Pennsylvania",
    ]
    category = answer("Which category has the highest total sales?", text)
    assert category["facts"]["max_label"] == "Technology"
    region = answer("Which region has the highest total sales?", text)
    assert region["facts"]["max_label"] == "West"
