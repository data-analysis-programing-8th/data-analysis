from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_ANALYSIS_OUTPUT_DIR = BASE_DIR / "data_analysis" / "output"
MACHINE_LEARNING_OUTPUT_DIR = BASE_DIR / "machine_learning" / "output"

DATA_PATH = DATA_ANALYSIS_OUTPUT_DIR / "battery_labels.csv"
GRAPH_PATH = DATA_ANALYSIS_OUTPUT_DIR

SENSOR_COLUMNS = [
    "meas_v",
    "meas_a",
    "meas_t1",
    "meas_t2",
    "meas_p",
    "atmp_t",
    "thermal_t",
    "meas_ch4",
    "meas_co",
    "meas_co2",
    "meas_hcn",
    "meas_hcl",
    "meas_hf",
    "meas_n2o",
    "meas_no",
    "meas_no2",
    "meas_so2"
]

RANDOM_STATE = 42

COMMON_FOCUS_SENSORS = ("meas_p", "meas_t1", "meas_t2")
FOCUS_SENSORS_BY_METHOD = {
    "과충전": (*COMMON_FOCUS_SENSORS, "meas_co2"),
    "가열": (*COMMON_FOCUS_SENSORS, "meas_co", "meas_v", "thermal_t"),
}
