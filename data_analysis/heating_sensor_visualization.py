import argparse
import logging
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_PATH, DATA_ANALYSIS_OUTPUT_DIR
from data_analysis import sensor_gradiant as spikes
from data_analysis import sensor_visualization as curves

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = DATA_ANALYSIS_OUTPUT_DIR / "heating_sensor_groups"
GROUPINGS = (("bat_class",), ("soc_status",), ("bat_class", "soc_status"))
BATTERY_LABELS = {1: "원통형", 2: "파우치형", 3: "각형"}
SOC_LABELS = {1: "SOC 50%", 2: "SOC 100%"}
FLAT_SENSORS_BY_CLASS = {
    1: {"meas_a", "atmp_t", "meas_ch4", "meas_hcn", "meas_hcl", "meas_hf", "meas_so2"},
    2: {"meas_a", "atmp_t", "meas_hcn", "meas_hcl", "meas_hf", "meas_so2"},
    3: {"meas_a", "atmp_t", "meas_hcl", "meas_so2"},
}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상의 정수를 입력하세요.")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("0보다 큰 유한한 수를 입력하세요.")
    return number


def load_heating_data(input_path: str) -> pd.DataFrame:
    data = curves.load_sensor_data(input_path)
    required = {
        "exp_id", "rel_time", "tr_stage", "tr_method", "bat_class", "soc_status",
        *curves.SENSORS,
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {sorted(missing)}")
    data = data.loc[data["tr_method"].eq(1)].copy()
    if data.empty:
        raise ValueError("가열 실험(tr_method=1)이 없습니다.")
    if data["exp_id"].isna().any():
        raise ValueError("exp_id에 결측값이 있습니다.")
    for column, labels in (("bat_class", BATTERY_LABELS), ("soc_status", SOC_LABELS)):
        if not data[column].isin(labels).all():
            raise ValueError(f"{column}는 {list(labels)} 중 하나여야 합니다.")
        if data.groupby("exp_id")[column].nunique().gt(1).any():
            raise ValueError(f"동일 실험 안에서 {column} 값이 달라집니다.")
        data[column] = data[column].astype(int)
    times = pd.to_numeric(data["rel_time"], errors="coerce")
    if not (times.ge(0) & times.map(math.isfinite)).all():
        raise ValueError("rel_time은 0 이상의 유한한 수여야 합니다.")
    data["rel_time"] = times
    return data.sort_values(["exp_id", "rel_time"], ignore_index=True)


def prepare_views(data: pd.DataFrame, args: argparse.Namespace) -> dict:
    views = {}
    for use_cut in (False, True):
        timed = curves.add_end_time(data, use_cut, args.ambient_rise, args.thermal_limit)
        aligns = ["progress"] if use_cut else list(curves.ALIGNS)
        for align in aligns:
            note, xlabel = curves.describe_axis(align, use_cut)
            if use_cut:
                note = "실험 시작 0% ~ 분석 종료 100%, " + curves.CUT_NOTE
            selected = curves.select_range(curves.add_time_axis(timed, align), note)
            suffix = f"{align}_no_ambient" if use_cut else align
            views[suffix] = (selected, align, xlabel)
    return views


def iter_groups(data: pd.DataFrame):
    for columns in GROUPINGS:
        for values, rows in data.groupby(list(columns), sort=True):
            if not isinstance(values, tuple):
                values = (values,)
            conditions = dict(zip(columns, map(int, values)))
            key = "_".join(f"{column}_{value}" for column, value in conditions.items())
            labels = []
            if "bat_class" in conditions:
                code = conditions["bat_class"]
                labels.append(f"{BATTERY_LABELS[code]} (유형 {code})")
            if "soc_status" in conditions:
                code = conditions["soc_status"]
                labels.append(f"{SOC_LABELS[code]} (상태 {code})")
            yield key, " · ".join(labels), conditions, rows


def summarize_spikes(
    data: pd.DataFrame,
    args: argparse.Namespace,
    sensors: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, bool]:
    if sensors is None:
        sensors = spikes.SENSORS
    per_experiment = spikes.experiment_bins(data, list(sensors))
    mean = spikes.sensor_mean(per_experiment, args.min_experiments)
    usable = len(mean) >= 2 and len(spikes.calm_part(mean)) >= 2
    mean_gradient = spikes.smooth_gradient(mean, args.smooth) if usable else None
    rows = []
    for column, label in sensors.items():
        row = {
            "sensor": column, "sensor_label": label,
            "status": "no_spike" if usable else "insufficient_data",
            "spike_start_percent": float("nan"), "spike_end_percent": float("nan"),
            "peak_percent": float("nan"), "peak_robust_z": float("nan"),
            "stable_experiment_count": 0, "spike_experiment_count": 0,
            "outside_count": 0, "outside_percent": float("nan"),
            "stable_median_gradient": float("nan"), "spike_median_gradient": float("nan"),
        }
        if usable:
            gradient = spikes.smooth_gradient(per_experiment[column].unstack("exp_id"), args.smooth)
            calm = spikes.calm_part(gradient).mean().dropna()
            row.update(stable_experiment_count=len(calm), stable_median_gradient=calm.median())
            segment = spikes.find_spike(spikes.robust_z(mean_gradient[column]), args.z_threshold)
            if segment is not None:
                values = gradient.loc[segment["start"]:segment["end"]].mean().dropna()
                outside = spikes.count_outside(calm, values, segment["z"])
                row.update(
                    status="spike", spike_start_percent=segment["start"],
                    spike_end_percent=segment["end"], peak_percent=segment["peak"],
                    peak_robust_z=segment["z"], spike_experiment_count=len(values),
                    outside_count=outside,
                    outside_percent=100 * outside / len(values) if len(values) else float("nan"),
                    spike_median_gradient=values.median(),
                )
        rows.append(row)
    return pd.DataFrame(rows), usable


def save_groups(data: pd.DataFrame, views: dict, args: argparse.Namespace) -> pd.DataFrame:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    group_counts, spike_summaries = [], []
    for key, label, conditions, rows in iter_groups(data):
        experiment_ids = rows["exp_id"].unique()
        logger.info("가열 · %s · 실험 %s개", label, len(experiment_ids))
        plot_count = 0
        for suffix, (frame, align, xlabel) in views.items():
            selected = frame.loc[frame["exp_id"].isin(experiment_ids)]
            if selected.empty:
                logger.warning("%s: %s 분석 구간이 없어 생략합니다.", key, suffix)
                continue
            path = output_dir / f"heating_{suffix}_{key}.png"
            title = f"가열 · {label}\n분석 실험 {selected['exp_id'].nunique()}개"
            fig = curves.plot_sensors(
                selected, 1, align, xlabel, args.min_experiments, str(path), title=title
            )
            if not args.show:
                plt.close(fig)
            plot_count += 1

        cut_frame = views["progress_no_ambient"][0]
        selected = cut_frame.loc[cut_frame["exp_id"].isin(experiment_ids)]
        boxplot_saved = False
        if not selected.empty:
            summary, usable = summarize_spikes(selected, args)
            summary.insert(0, "group", key)
            summary.insert(1, "group_label", label)
            spike_summaries.append(summary)
            if usable:
                path = output_dir / f"heating_spike_boxplot_{key}.png"
                title = (
                    f"가열 · {label} · 분석 실험 {selected['exp_id'].nunique()}개\n"
                    "안정 구간 대비 급변 구간 기울기"
                )
                fig = spikes.plot_spike_boxplot(
                    selected, 1, args.z_threshold, args.smooth, args.min_experiments, str(path),
                    title=title,
                )
                if not args.show:
                    plt.close(fig)
                boxplot_saved = True
            else:
                logger.warning("%s: 평균선의 실험 수 또는 안정 구간이 부족해 boxplot을 생략합니다.", key)
        else:
            logger.warning("%s: 온도 기준 제외 후 분석 구간이 없어 boxplot을 생략합니다.", key)

        group_counts.append({
            "group": key, "group_label": label,
            "bat_class": conditions.get("bat_class"), "soc_status": conditions.get("soc_status"),
            "experiment_count": len(experiment_ids),
            "analysis_experiment_count": selected["exp_id"].nunique(),
            "sensor_plot_count": plot_count, "spike_boxplot_saved": boxplot_saved,
        })

    counts = pd.DataFrame(group_counts)
    counts.to_csv(output_dir / "group_counts.csv", index=False, encoding="utf-8-sig")
    if spike_summaries:
        pd.concat(spike_summaries, ignore_index=True).to_csv(
            output_dir / "spike_summary.csv", index=False, encoding="utf-8-sig"
        )
    return counts


def save_gradient_groups(data: pd.DataFrame, args: argparse.Namespace) -> int:
    timed = curves.add_end_time(data, True, args.ambient_rise, args.thermal_limit)
    progress = curves.select_range(
        curves.add_time_axis(timed, "progress"), "평균 미분: 주변·열화상 온도 급상승 이후 제외"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selections, values, experiment_counts, summaries = [], [], [], []
    saved = 0
    for code, rows in progress.groupby("bat_class", sort=True):
        code = int(code)
        per_experiment = spikes.experiment_bins(rows, list(curves.SENSORS))
        mean = spikes.sensor_mean(per_experiment, args.min_experiments)
        if len(mean) < 2:
            logger.warning("유형 %s: 평균선을 미분할 구간이 부족해 생략합니다.", code)
            continue
        columns = [column for column in curves.SENSORS if column not in FLAT_SENSORS_BY_CLASS[code]]
        sensors = {column: curves.SENSORS[column] for column in columns}
        summary, usable = summarize_spikes(rows, args, sensors)
        if not usable:
            logger.warning("유형 %s: 안정 구간이 부족해 boxplot을 생략합니다.", code)
            continue
        smoothed = mean[columns].rolling(args.smooth, center=True, min_periods=1).mean()
        gradient = spikes.smooth_gradient(mean[columns], args.smooth)
        counts = per_experiment.groupby("time_bin").size()
        path = output_dir / f"heating_spike_boxplot_selected_bat_class_{code}.png"
        title = (
            f"가열 · {BATTERY_LABELS[code]} (유형 {code}) · 실험 {rows['exp_id'].nunique()}개 · {len(columns)}종 센서\n"
            "안정 구간 대비 급변 구간 기울기"
        )
        fig = spikes.plot_spike_boxplot(
            rows, 1, args.z_threshold, args.smooth, args.min_experiments, str(path),
            title=title, sensors=sensors,
        )
        if not args.show:
            plt.close(fig)
        summary.insert(0, "bat_class", code)
        summary.insert(1, "battery_type", BATTERY_LABELS[code])
        summaries.append(summary)
        for column, label in curves.SENSORS.items():
            selected = column in columns
            selections.append({
                "bat_class": code, "battery_type": BATTERY_LABELS[code],
                "sensor": column, "sensor_label": label, "included": selected,
                "selection_reason": "평균에 변화가 보임" if selected else "시각적으로 평균이 거의 수평",
                "mean_min": mean[column].min(), "mean_max": mean[column].max(),
            })
            if selected:
                values.append(pd.DataFrame({
                    "bat_class": code, "battery_type": BATTERY_LABELS[code],
                    "sensor": column, "progress_percent": mean.index,
                    "mean": mean[column].to_numpy(), "smoothed_mean": smoothed[column].to_numpy(),
                    "gradient_per_percent": gradient[column].to_numpy(),
                    "experiment_count": counts.reindex(mean.index).to_numpy(),
                }))
        experiment_counts.append(pd.DataFrame({
            "bat_class": code, "battery_type": BATTERY_LABELS[code],
            "progress_percent": counts.index, "experiment_count": counts.to_numpy(),
            "used_for_mean": counts.ge(args.min_experiments).to_numpy(),
        }))
        logger.info(
            "%s: %s종 센서의 안정·급변 구간 기울기 boxplot을 저장했습니다: %s",
            BATTERY_LABELS[code], len(columns), path,
        )
        saved += 1
    if selections:
        pd.DataFrame(selections).to_csv(output_dir / "sensor_selection.csv", index=False, encoding="utf-8-sig")
        pd.concat(values, ignore_index=True).to_csv(output_dir / "mean_gradients.csv", index=False, encoding="utf-8-sig")
        pd.concat(experiment_counts, ignore_index=True).to_csv(
            output_dir / "experiment_counts.csv", index=False, encoding="utf-8-sig"
        )
        pd.concat(summaries, ignore_index=True).to_csv(
            output_dir / "selected_spike_summary.csv", index=False, encoding="utf-8-sig"
        )
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="가열 실험을 배터리 유형별·SOC별·유형×SOC별로 나누어 저장합니다. "
        "그룹마다 17종 센서 추이(start/runaway/progress/progress_no_ambient) 4장과 "
        "기존 7종 센서 급변 boxplot 1장, 그룹별 실험 수와 급변 요약 CSV를 저장합니다. "
        "유형별로 평균이 거의 수평인 센서를 제외한 기울기 boxplot도 같은 폴더에 selected 파일명으로 저장합니다."
    )
    parser.add_argument("--input_path", default=str(DATA_PATH), help="전처리한 센서 CSV 경로")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), help="그룹별 결과를 저장할 폴더")
    parser.add_argument("--ambient_rise", type=positive_float, default=5.0, help="주변 온도 제외 기준 상승량 (℃, 기본값: 5)")
    parser.add_argument("--thermal_limit", type=positive_float, default=200.0, help="열화상 온도 제외 기준 (℃, 기본값: 200)")
    parser.add_argument("--min_experiments", type=positive_int, default=5, help="평균선에 필요한 최소 실험 수 (기본값: 5)")
    parser.add_argument("--z_threshold", type=positive_float, default=5.0, help="급변 구간의 강건 z 절댓값 기준 (기본값: 5)")
    parser.add_argument("--smooth", type=positive_int, default=3, help="미분 전 이동평균 구간 수 (기본값: 3)")
    parser.add_argument(
        "--gradient_only", "--boxplot_only", dest="gradient_only", action="store_true",
        help="평균이 거의 수평인 센서를 제외한 유형별 기울기 boxplot과 관련 CSV만 저장",
    )
    parser.add_argument("--show", action="store_true", help="저장 후 그래프 창을 모두 표시")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    try:
        data = load_heating_data(args.input_path)
    except (OSError, ValueError) as error:
        logger.error("입력 데이터를 확인하세요: %s", error)
        return 1
    if not args.gradient_only:
        counts = save_groups(data, prepare_views(data, args), args)
        logger.info(
            "%s개 그룹, 센서 추이 %s장, boxplot %s장을 저장했습니다: %s",
            len(counts), counts["sensor_plot_count"].sum(), counts["spike_boxplot_saved"].sum(), args.output_dir,
        )
    gradient_count = save_gradient_groups(data, args)
    logger.info("유형별 안정·급변 구간 기울기 boxplot %s장을 저장했습니다.", gradient_count)
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
