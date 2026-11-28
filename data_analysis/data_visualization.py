import os
import sys
import logging
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_PATH, DATA_ANALYSIS_OUTPUT_DIR

logger = logging.getLogger(__name__)

DEFAULT_INPUT_PATH = str(DATA_PATH)
DEFAULT_OUTPUT_DIR = str(DATA_ANALYSIS_OUTPUT_DIR)

STAGES = list(range(1, 7))
STAGE_LABELS = [f"{stage}단계" for stage in STAGES]
COLORS = ["#3d7ca6", "#49a598", "#d3ae48", "#e18b43", "#cf5959", "#8564a5"]
METHODS = {
    None: {"name": "전체", "file": "all"},
    1: {"name": "가열", "file": "heating"},
    2: {"name": "과충전", "file": "overcharge"},
}
GROUP_LABELS = {
    "bat_class": "배터리 유형",
    "soc_status": "충전 상태",
}
DWELL_NOTE = (
    "잔류 시간 = 현재 관측부터 다음 관측까지의 시간을 현재 단계에 배정한 합계 · split을 합쳐 실험별 계산\n"
    "마지막 관측 이후는 미포함: 종료 단계의 시간은 하한값 · 미관측 단계는 잔류 시간 통계에서 제외"
)


def load_data(input_path: str) -> pd.DataFrame:
    """분석용 컬럼만 읽고 시간 및 레이블의 유효성을 확인한다."""
    columns = {
        "exp_id", "rel_time", "tr_stage", "t_stage", "tr_method", "split",
        "bat_class", "soc_status",
    }
    data = pd.read_csv(
        input_path, usecols=lambda name: name in columns,
        dtype={"exp_id": str}, encoding="utf-8-sig",
    )
    if "tr_stage" not in data and "t_stage" in data:
        data = data.rename(columns={"t_stage": "tr_stage"})
    required = {"exp_id", "rel_time", "tr_stage", "tr_method"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {sorted(missing)}")
    if data.empty or data["exp_id"].isna().any():
        raise ValueError("데이터가 비어 있거나 exp_id에 결측값이 있습니다.")
    for column in ("rel_time", "tr_stage", "tr_method"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column]).all():
            raise ValueError(f"{column}에 결측값 또는 유효하지 않은 숫자가 있습니다.")
    if not data["tr_stage"].isin(STAGES).all():
        raise ValueError("tr_stage는 1~6의 정수여야 합니다.")
    if not data["tr_method"].isin([1, 2]).all():
        raise ValueError("tr_method는 1(가열) 또는 2(과충전)여야 합니다.")
    if data.groupby("exp_id")["tr_method"].nunique().gt(1).any():
        raise ValueError("동일 실험 안에서 tr_method 값이 달라집니다.")
    for column, allowed in (("bat_class", [1, 2, 3]), ("soc_status", [1, 2])):
        if column not in data:
            continue
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not data[column].isin(allowed).all():
            raise ValueError(f"{column}는 {allowed} 중 하나여야 합니다.")
        if data.groupby("exp_id")[column].nunique().gt(1).any():
            raise ValueError(f"동일 실험 안에서 {column} 값이 달라집니다.")
        data[column] = data[column].astype(int)
    if data.duplicated(["exp_id", "rel_time"]).any():
        raise ValueError("동일 실험의 관측 시각이 중복되어 잔류 시간을 확정할 수 없습니다.")
    if "split" not in data:
        data["split"] = "전체"
    data["split"] = data["split"].fillna("미지정")
    data[["tr_stage", "tr_method"]] = data[["tr_stage", "tr_method"]].astype(int)
    logger.info(
        f"레이블 데이터 {len(data)}행, 실험 {data['exp_id'].nunique()}개를 불러왔습니다."
    )
    return data.sort_values(["exp_id", "rel_time"], ignore_index=True)


def calculate_dwell_times(data: pd.DataFrame) -> pd.DataFrame:
    """현재 관측부터 다음 관측까지를 현재 단계에 배정하고, 재진입 시간은 합산한다.

    split을 합쳐 실험별로 계산하며 마지막 관측 이후의 시간은 추정하지 않는다.
    관측 사이에 현재 레이블이 유지된다고 가정한다. 미관측 단계는 제외한다.
    """
    ordered = data.sort_values(["exp_id", "rel_time"], ignore_index=True)
    next_time = ordered.groupby("exp_id")["rel_time"].shift(-1)
    intervals = ordered.assign(
        dwell_seconds=(next_time - ordered["rel_time"]).fillna(0),
        ends_at_observation_end=next_time.isna(),
    )
    return intervals.groupby(["exp_id", "tr_method", "tr_stage"], as_index=False).agg(
        sample_count=("rel_time", "size"),
        first_observed_seconds=("rel_time", "min"),
        last_observed_seconds=("rel_time", "max"),
        dwell_seconds=("dwell_seconds", "sum"),
        ends_at_observation_end=("ends_at_observation_end", "any"),
    )


def summarize(data: pd.DataFrame, dwell: pd.DataFrame) -> pd.DataFrame:
    counts = data.groupby("tr_stage").size().reindex(STAGES, fill_value=0)
    grouped = dwell.groupby("tr_stage")["dwell_seconds"]
    summary = grouped.agg(
        experiment_count="size", total_dwell_seconds="sum",
        mean_dwell_seconds="mean", median_dwell_seconds="median",
        min_dwell_seconds="min", max_dwell_seconds="max",
    ).reindex(STAGES)
    summary["q1_dwell_seconds"] = grouped.quantile(0.25)
    summary["q3_dwell_seconds"] = grouped.quantile(0.75)
    summary["observation_end_count"] = (
        dwell.groupby("tr_stage")["ends_at_observation_end"].sum().reindex(STAGES, fill_value=0)
    )
    for column in ("experiment_count", "total_dwell_seconds"):
        summary[column] = summary[column].fillna(0)
    summary["experiment_count"] = summary["experiment_count"].astype(int)
    summary["sample_count"] = counts
    summary["sample_percent"] = counts / len(data) * 100
    total_seconds = summary["total_dwell_seconds"].sum()
    summary["dwell_percent"] = (
        summary["total_dwell_seconds"] / total_seconds * 100 if total_seconds > 0 else 0.0
    )
    summary["total_experiment_count"] = data["exp_id"].nunique()
    return summary.rename_axis("tr_stage").reset_index()


def save_plot(
    fig: plt.Figure,
    ax: plt.Axes,
    title: str,
    output_path: str,
    note: str = "",
) -> plt.Figure:
    ax.set_xlabel("열폭주 레이블 (tr_stage)", fontsize=12)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=16)

    if note:
        fig.text(0.5, 0.02, note, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.12 if note else 0, 1, 0.94))
    fig.savefig(output_path, dpi=200)
    logger.info(f"그래프를 저장했습니다: {output_path}")
    return fig


def plot_stage_counts(
    data: pd.DataFrame, name: str, output_path: str
) -> plt.Figure:
    split_counts = pd.crosstab(data["tr_stage"], data["split"]).reindex(
        STAGES, fill_value=0
    )
    bottom = np.zeros(len(STAGES))

    fig, ax = plt.subplots(figsize=(10, 6))
    for split in split_counts:
        values = split_counts[split].to_numpy()
        ax.bar(STAGES, values, bottom=bottom, label=split, width=0.65)
        bottom += values
    for stage, count in zip(STAGES, bottom):
        ax.annotate(
            f"{count:,.0f}",
            (stage, count),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
    ax.set_ylabel("관측 행 수", fontsize=12)
    ax.set_xticks(STAGES, STAGE_LABELS)
    ax.set_ylim(0, max(1, bottom.max() * 1.18))
    ax.legend(frameon=False)

    title = (
        f"{name} 실험의 레이블별 데이터 개수 (split별 누적)\n"
        f"{len(data):,}행 · 실험 {data['exp_id'].nunique()}개"
    )
    return save_plot(fig, ax, title, output_path)


def plot_stage_ratio(
    summary: pd.DataFrame, name: str, output_path: str
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(STAGES, summary["sample_percent"], color=COLORS, width=0.65)
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_ylabel("해당 범위의 전체 행 대비 (%)", fontsize=12)
    ax.set_xticks(STAGES, STAGE_LABELS)
    ax.set_ylim(0, 105)

    title = f"{name} 실험의 레이블별 데이터 비율"
    return save_plot(fig, ax, title, output_path)


def plot_stage_dwell(
    dwell: pd.DataFrame,
    summary: pd.DataFrame,
    name: str,
    output_path: str,
) -> plt.Figure:
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(10, 7))
    for stage, color in zip(STAGES, COLORS):
        values = dwell.loc[dwell["tr_stage"].eq(stage), "dwell_seconds"]
        if values.empty:
            continue
        box = ax.boxplot(
            values,
            positions=[stage],
            widths=0.5,
            manage_ticks=False,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "#222222", "linewidth": 1.5},
        )
        box["boxes"][0].set(facecolor=color, alpha=0.35)
        ax.scatter(
            stage + rng.uniform(-0.16, 0.16, len(values)),
            values,
            s=12,
            color=color,
            alpha=0.6,
            zorder=3,
        )
        ax.plot(stage, values.mean(), "kD", markersize=4)
    ax.plot([], [], "kD", markersize=4, label="평균")
    ax.set_ylabel("관측된 잔류 시간 (초)", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)

    # 각 단계가 관측된 실험 수를 함께 표시한다.
    labels = [
        f"{stage}단계\nn={count}"
        for stage, count in zip(STAGES, summary["experiment_count"])
    ]
    title = (
        f"{name} · 레이블별 잔류 시간 (이상치 제거 없음)\n"
        "상자: 사분위수 / 선: 중앙값 / 점: 모든 실험"
    )
    ax.set_xticks(STAGES, labels)
    return save_plot(fig, ax, title, output_path, DWELL_NOTE)


def plot_stage_time_ratio(
    summary: pd.DataFrame, name: str, output_path: str
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(STAGES, summary["dwell_percent"], color=COLORS, width=0.65)
    ax.bar_label(
        bars,
        labels=[
            f"{row.dwell_percent:.1f}%\n{row.total_dwell_seconds:,.0f}초"
            for row in summary.itertuples()
        ],
        padding=4,
        fontsize=10,
    )
    ax.set_ylabel("전체 관측 시간 대비 (%)", fontsize=12)
    ax.set_xticks(STAGES, STAGE_LABELS)
    ax.set_ylim(0, 105)

    title = f"{name} 실험의 레이블별 누적 관측 시간과 비율"
    return save_plot(fig, ax, title, output_path, DWELL_NOTE)


def save_heating_dwell_groups(
    data: pd.DataFrame,
    dwell: pd.DataFrame,
    output_dir: str,
    show: bool = False,
) -> None:
    """가열 잔류 시간만 배터리 유형, 충전 상태, 두 조건의 조합으로 나눈다."""
    if not set(GROUP_LABELS).issubset(data.columns):
        logger.warning("bat_class 또는 soc_status가 없어 가열 조건별 그래프를 생략합니다.")
        return

    heating = data[data["tr_method"] == 1]
    if heating.empty:
        return
    group_dir = os.path.join(output_dir, "heating_stage_dwell_groups")
    os.makedirs(group_dir, exist_ok=True)

    metadata = heating[["exp_id", *GROUP_LABELS]].drop_duplicates("exp_id")
    heating_dwell = dwell[dwell["tr_method"] == 1].merge(
        metadata, on="exp_id", validate="many_to_one"
    )
    for columns in (["bat_class"], ["soc_status"], ["bat_class", "soc_status"]):
        for values, rows in heating.groupby(columns, sort=True):
            if not isinstance(values, tuple):
                values = (values,)
            conditions = dict(zip(columns, values))
            suffix = "_".join(
                f"{column}_{value}" for column, value in conditions.items()
            )
            note = " · ".join(
                f"{GROUP_LABELS[column]} {value}"
                for column, value in conditions.items()
            )
            times = heating_dwell[heating_dwell["exp_id"].isin(rows["exp_id"].unique())]
            summary = summarize(rows, times)
            output_path = os.path.join(
                group_dir, f"heating_stage_dwell_{suffix}.png"
            )
            name = f"가열 · {note}\n실험 {rows['exp_id'].nunique()}개"
            fig = plot_stage_dwell(times, summary, name, output_path)
            if not show:
                plt.close(fig)

def parse_args() -> argparse.Namespace:
    arg_parser = argparse.ArgumentParser(
        description="레이블별 데이터 개수, 데이터 비율, 실험별 잔류 시간, 누적 관측 시간을 "
        "각각 별도 그래프로 표현하는 스크립트입니다. "
        "전체/가열/과충전별로 4장씩 총 12장을 저장합니다. "
        "가열 잔류 시간은 배터리 유형별·충전 상태별·두 조건 조합별로 추가 저장합니다."
    )
    arg_parser.add_argument(
        "--input_path",
        "--data",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="preprocessing.py로 만든 csv 파일 경로를 지정합니다. (기본값: data_analysis/output/battery_labels.csv)",
    )
    arg_parser.add_argument(
        "--output_dir",
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="그래프 이미지를 저장할 폴더를 지정합니다. "
        "폴더가 없으면 생성합니다. (기본값: data_analysis/output)",
    )
    arg_parser.add_argument(
        "--show",
        action="store_true",
        help="그래프를 모두 저장한 뒤 각각 창으로 띄웁니다.",
    )
    return arg_parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    if not os.path.isfile(args.input_path):
        logger.error(f"입력 파일이 존재하지 않습니다: {args.input_path}")
        return 1

    try:
        data = load_data(args.input_path)
        dwell = calculate_dwell_times(data)
        os.makedirs(args.output_dir, exist_ok=True)
        for method, info in METHODS.items():
            rows = data if method is None else data[data["tr_method"] == method]
            times = dwell if method is None else dwell[dwell["tr_method"] == method]
            if rows.empty:
                continue
            summary = summarize(rows, times)
            plots = [
                ("stage_counts", plot_stage_counts, (rows,)),
                ("stage_ratio", plot_stage_ratio, (summary,)),
                ("stage_dwell", plot_stage_dwell, (times, summary)),
                ("stage_time_ratio", plot_stage_time_ratio, (summary,)),
            ]
            for filename, plot, plot_args in plots:
                output_path = os.path.join(
                    args.output_dir, f"{info['file']}_{filename}.png"
                )
                fig = plot(*plot_args, info["name"], output_path)
                if not args.show:
                    plt.close(fig)

        save_heating_dwell_groups(data, dwell, args.output_dir, args.show)
    except (OSError, ValueError) as exc:
        logger.error(f"분석에 실패했습니다: {exc}")
        return 1

    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
