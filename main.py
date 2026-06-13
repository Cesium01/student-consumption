from __future__ import annotations

import io
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib_cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CSV_FILE = Path("14组 在校大学生日常消费情况调查问卷统计情况.csv")
OUTPUT_DIR = Path("outputs")

GENDER_COL = "1. 你的性别？"
GRADE_COL = "2. 你的年级？"
ALLOWANCE_COL = "4. 你平均每月的生活费（包括伙食、购物、娱乐等所有开销）大约是多少？"
SPENDING_ITEM_COL = "5. 你每月最主要的开支项目是？（）"
FOOD_COL = "· 餐饮支出：_______ 元"
ACCOUNTING_COL = "7. 你是否有记账习惯？"
BUDGET_COL = "8. 你会为自己做每月的消费预算吗？"
IMPULSE_COL = "9. 当你遇到很想买但非必需的商品（如新款球鞋、游戏皮肤、盲盒）时，通常会？"
SOCIAL_OVERRUN_COL = "10. 你是否会因为社交（如聚餐、送礼物、团建）而产生超出计划的支出？"

ALLOWANCE_VALUE_MAP = {
    "1000元以下": 750,
    "1001-1500元": 1250,
    "1501-2000元": 1750,
    "2001-2500元": 2250,
    "2501-3000元": 2750,
    "3000元以上": 3250,
}

GRADE_ORDER = ["大一", "大二", "大三", "大四", "研究生及以上"]
ALLOWANCE_ORDER = list(ALLOWANCE_VALUE_MAP)


def configure_environment() -> None:
    """设置中文输出和 matplotlib 中文字体。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def read_survey_csv(path: Path) -> pd.DataFrame:
    """读取导出的 CSV，兼容常见中文编码。"""
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, "无法识别 CSV 编码")


def allowance_to_number(value: object) -> float | None:
    """把生活费区间换算成代表值，便于求平均值。"""
    if pd.isna(value):
        return None
    return ALLOWANCE_VALUE_MAP.get(str(value).strip())


def food_cost_to_number(value: object) -> float | None:
    """
    餐饮列可能是“1001-2000元〖1100〗”或“1000元以下”。
    优先提取括号里的实际数字，提取不到时再用区间代表值。
    """
    if pd.isna(value):
        return None

    text = str(value)
    bracket_number = re.search(r"〖\s*(\d+(?:\.\d+)?)\s*〗", text)
    if bracket_number:
        return float(bracket_number.group(1))

    range_map = {
        "1000元以下": 750,
        "1001-2000元": 1500,
        "2001-3000元": 2500,
        "3001-4000元": 3500,
    }
    for key, number in range_map.items():
        if key in text:
            return number
    return None


def normalize_spending_item(item: str) -> str:
    """把“餐饮（食堂/外卖/聚餐）”简化成“餐饮”。"""
    item = item.strip()
    if not item:
        return "未填写"
    return re.split(r"[（(〖]", item, maxsplit=1)[0].strip()


def count_spending_items(series: pd.Series) -> pd.Series:
    """统计多选题中每个消费项目被提及的次数。"""
    items: list[str] = []
    for value in series.dropna():
        parts = str(value).split("┋")
        items.extend(normalize_spending_item(part) for part in parts)
    return pd.Series(items, name="消费项目").value_counts()


def add_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """增加可用于计算的数值列。"""
    df = df.copy()
    df["月生活费估算值"] = df[ALLOWANCE_COL].apply(allowance_to_number)
    df["餐饮支出估算值"] = df[FOOD_COL].apply(food_cost_to_number)
    return df


def print_basic_info(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("1. 数据基本信息")
    print("=" * 60)
    print("\n前 5 行数据：")
    print(df.head())

    buffer = io.StringIO()
    df.info(buf=buffer)
    print("\nDataFrame.info()：")
    print(buffer.getvalue())


def print_analysis(df: pd.DataFrame, spending_counts: pd.Series) -> dict[str, pd.DataFrame]:
    print("=" * 60)
    print("2. 统计分析结果")
    print("=" * 60)

    valid_count = len(df)
    average_allowance = df["月生活费估算值"].mean()
    average_food_cost = df["餐饮支出估算值"].mean()
    accounting_rate = (df[ACCOUNTING_COL] != "从不记账").mean() * 100

    print(f"\n有效问卷数量：{valid_count} 份")
    print(f"平均月生活费（按区间代表值估算）：{average_allowance:.2f} 元")
    print(f"平均餐饮支出（按填写值/区间估算）：{average_food_cost:.2f} 元")
    print(f"有记账习惯的比例：{accounting_rate:.2f}%")

    print("\n不同性别学生的平均生活费：")
    gender_allowance = (
        df.groupby(GENDER_COL)["月生活费估算值"]
        .mean()
        .round(2)
        .reset_index(name="平均月生活费")
    )
    print(gender_allowance.to_string(index=False))

    print("\n不同年级学生的平均生活费：")
    grade_allowance = (
        df.groupby(GRADE_COL)["月生活费估算值"]
        .mean()
        .reindex([grade for grade in GRADE_ORDER if grade in df[GRADE_COL].unique()])
        .round(2)
        .reset_index(name="平均月生活费")
    )
    print(grade_allowance.to_string(index=False))

    print("\n生活费区间分布：")
    allowance_distribution = (
        df[ALLOWANCE_COL]
        .value_counts()
        .reindex([item for item in ALLOWANCE_ORDER if item in df[ALLOWANCE_COL].unique()])
        .reset_index()
    )
    allowance_distribution.columns = ["生活费区间", "人数"]
    print(allowance_distribution.to_string(index=False))

    print("\n主要消费项目提及次数：")
    spending_table = spending_counts.reset_index()
    spending_table.columns = ["消费项目", "提及次数"]
    print(spending_table.to_string(index=False))

    print("\n记账习惯统计：")
    accounting_table = df[ACCOUNTING_COL].value_counts().reset_index()
    accounting_table.columns = ["记账习惯", "人数"]
    print(accounting_table.to_string(index=False))

    print("\n消费预算统计：")
    budget_table = df[BUDGET_COL].value_counts().reset_index()
    budget_table.columns = ["消费预算", "人数"]
    print(budget_table.to_string(index=False))

    print("\n非必需品购买态度统计：")
    impulse_table = df[IMPULSE_COL].value_counts().reset_index()
    impulse_table.columns = ["购买态度", "人数"]
    print(impulse_table.to_string(index=False))

    print("\n社交支出超支情况统计：")
    social_table = df[SOCIAL_OVERRUN_COL].value_counts().reset_index()
    social_table.columns = ["社交超支情况", "人数"]
    print(social_table.to_string(index=False))

    male_data = df[df[GENDER_COL] == "男"]
    female_data = df[df[GENDER_COL] == "女"]
    print("\n条件筛选示例：")
    print(f"男生样本数量：{len(male_data)}，平均月生活费：{male_data['月生活费估算值'].mean():.2f} 元")
    print(f"女生样本数量：{len(female_data)}，平均月生活费：{female_data['月生活费估算值'].mean():.2f} 元")

    return {
        "gender_allowance": gender_allowance,
        "grade_allowance": grade_allowance,
        "allowance_distribution": allowance_distribution,
        "spending_table": spending_table,
        "accounting_table": accounting_table,
        "budget_table": budget_table,
        "impulse_table": impulse_table,
        "social_table": social_table,
    }


def save_table(table: pd.DataFrame, filename: str) -> None:
    table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")


def add_bar_labels(ax: plt.Axes) -> None:
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)


def make_charts(tables: dict[str, pd.DataFrame], spending_counts: pd.Series) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    top_spending = spending_counts.head(8)
    plt.figure(figsize=(9, 6))
    wedges, _, _ = plt.pie(
        top_spending,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 3 else "",
        startangle=90,
        counterclock=False,
    )
    plt.legend(
        wedges,
        top_spending.index,
        title="消费项目",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    plt.title("主要消费项目提及次数占比")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_主要消费项目饼图.png", dpi=160)
    plt.close()

    grade_table = tables["grade_allowance"]
    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.bar(grade_table[GRADE_COL], grade_table["平均月生活费"], color="#4C78A8")
    ax.set_title("不同年级平均月生活费对比")
    ax.set_xlabel("年级")
    ax.set_ylabel("平均月生活费（元）")
    add_bar_labels(ax)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_不同年级平均生活费柱状图.png", dpi=160)
    plt.close()

    distribution_table = tables["allowance_distribution"]
    plt.figure(figsize=(9, 5))
    ax = plt.gca()
    ax.plot(
        distribution_table["生活费区间"],
        distribution_table["人数"],
        marker="o",
        linewidth=2,
        color="#F58518",
    )
    ax.set_title("月生活费区间人数变化")
    ax.set_xlabel("月生活费区间")
    ax.set_ylabel("人数")
    ax.grid(alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_生活费区间人数折线图.png", dpi=160)
    plt.close()

    accounting_table = tables["accounting_table"]
    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.barh(accounting_table["记账习惯"], accounting_table["人数"], color="#54A24B")
    ax.set_title("记账习惯人数统计")
    ax.set_xlabel("人数")
    for container in ax.containers:
        ax.bar_label(container, padding=3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_记账习惯条形图.png", dpi=160)
    plt.close()


def save_summary_tables(tables: dict[str, pd.DataFrame]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name, table in tables.items():
        save_table(table, f"{name}.csv")


def print_conclusions(df: pd.DataFrame, spending_counts: pd.Series) -> None:
    top_item = spending_counts.index[0]
    top_allowance = df[ALLOWANCE_COL].value_counts().idxmax()
    top_accounting = df[ACCOUNTING_COL].value_counts().idxmax()
    top_budget = df[BUDGET_COL].value_counts().idxmax()

    print("=" * 60)
    print("3. 简要结论")
    print("=" * 60)
    print(f"（1）样本中最常见的生活费区间是：{top_allowance}。")
    print(f"（2）最主要的消费项目是：{top_item}，说明日常刚性消费占比较高。")
    print(f"（3）最常见的记账情况是：{top_accounting}。")
    print(f"（4）预算执行方面，选择“{top_budget}”的人数最多。")
    print("（5）问卷没有一周每日消费字段，因此折线图使用生活费区间人数变化来展示分布趋势。")


def main() -> None:
    configure_environment()

    df = read_survey_csv(CSV_FILE)
    df = add_numeric_columns(df)
    spending_counts = count_spending_items(df[SPENDING_ITEM_COL])

    print_basic_info(df)
    tables = print_analysis(df, spending_counts)
    save_summary_tables(tables)
    make_charts(tables, spending_counts)
    print_conclusions(df, spending_counts)

    print(f"\n图表和统计表已保存到：{OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
