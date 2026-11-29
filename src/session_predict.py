"""Runs the section LSTM on one Unity driving session exported by ReportManager.

Input  (session folder): driving_log.csv (one row per physics step), section_results.json (deductions).
Output (session folder): sections.jsonl (inference records of the checkpoint's data contract: v1 per route point,
v2 per scoring task), predictions.json.
"""

import argparse
import csv
import json
import math
from pathlib import Path

if __package__:
    from .baseline import DEFAULT_LABEL_THRESHOLD, LSTMBaseline
else:
    from baseline import DEFAULT_LABEL_THRESHOLD, LSTMBaseline

DRIVING_LOG_FILE = "driving_log.csv"
SECTION_RESULT_FILE = "section_results.json"
SECTION_RECORD_FILE = "sections.jsonl"
PREDICTION_FILE = "predictions.json"
POINT_NUMBER_COLUMN = "point_number"
# Unity writes 1 / Time.fixedDeltaTime as float, so 50 Hz may arrive as 49.99999.
SAMPLE_RATE_TOLERANCE_HZ = 0.01
# Unity CarController: steering is signed, pedals are analog 0~1; driving direction comes from the gear.
CONTROL_INPUT_RANGES = {"steering_input": (-1.0, 1.0), "throttle_input": (0.0, 1.0), "brake_input": (0.0, 1.0)}
# Pre-analog schemas (marked by brake_applied) recorded reverse as a negative throttle.
PRE_ANALOG_THROTTLE_RANGE = (-1.0, 1.0)
# Gear is one-hot encoded; exactly one gear column is 1 in every sample.
GEAR_FEATURES = ("gear_park", "gear_reverse", "gear_neutral", "gear_drive")
# Unity exports the parking brake and VehicleSystems toggles as 0/1 flags (brake_applied is the pre-analog brake).
# Section flags are Unity DrivingSectionTraits (the scoring rules of the section) and the finish-approach flag;
# several can be 1 at once, e.g. a left turn with an emergency stop.
SECTION_FEATURES = ("section_start", "section_acceleration", "section_emergency", "section_hill_stop", "section_signal",
                    "section_left_turn", "section_right_turn", "section_parking", "section_finish_approach")
BINARY_FEATURES = GEAR_FEATURES + ("brake_applied", "parking_brake_on", "engine_on", "left_signal_on", "right_signal_on",
                                   "hazard_on", "headlight_on", "high_beam_on", "seat_belt_on", "horn_on") + SECTION_FEATURES
# Unity exports time_s to three decimals, giving at most 0.001 seconds of interval rounding.
SAMPLE_TIME_TOLERANCE_SECONDS = 0.0011

# Data contract v2: one record per scoring task instead of one per route point.
TASK_SCHEMA_VERSION = 2
# Unity command name (DrivingScoringSettings; case-insensitive, step suffix removed) -> task. The finish command's
# point has no samples; its turn signal is judged on the approach, which the finish-approach flag marks.
COMMAND_TASKS = {"start": "start", "hill": "hill", "on_emergency": "emergency", "signal": "signal",
                 "left": "left_turn", "right": "right_turn", "t_test": "parking", "fast": "acceleration",
                 "end": "finish_approach"}
# Task -> Unity section flag (DrivingSectionTraits) that is on exactly where the task's judge scores, so a task record
# starts and ends with its judge: only the hill stop step, and the acceleration and parking runs without exit steps.
TASK_SECTION_FLAGS = {"start": "section_start", "hill": "section_hill_stop", "emergency": "section_emergency",
                      "signal": "section_signal", "left_turn": "section_left_turn", "right_turn": "section_right_turn",
                      "parking": "section_parking", "acceleration": "section_acceleration",
                      "finish_approach": "section_finish_approach"}
# Frames no judge scores (such as the hill approach) still carry course-wide deductions like speeding.
TRANSIT_TASK = "transit"
TASK_NAMES = tuple(TASK_SECTION_FLAGS) + (TRANSIT_TASK,)
TASK_FEATURES = tuple(f"task_{name}" for name in TASK_NAMES)
# Seconds since the task record's first frame, and since its first stopped frame (0 before it). The time limits of
# the start, the hill pass, the emergency stop and the parking course are measured this way, and their maxima survive
# mean/max pooling, which drops the sequence length.
TASK_ELAPSED_FEATURE = "task_elapsed_s"
SINCE_FIRST_STOP_FEATURE = "since_first_stop_s"
# The task's timed measure divided by its Unity time limit, so every timed task crosses 1.0 where its judge deducts
# and one threshold is shared across tasks whose limits differ (0 for tasks without a time limit).
TIME_LIMIT_RATIO_FEATURE = "time_limit_ratio"
# Appended after the driving log features, in this order. A schema may list an earlier subset (checkpoints trained
# before time_limit_ratio), and only the listed features are computed.
TASK_DERIVED_FEATURES = TASK_FEATURES + (TASK_ELAPSED_FEATURE, SINCE_FIRST_STOP_FEATURE, TIME_LIMIT_RATIO_FEATURE)
# Unity DrivingScoringSettings.stoppedSpeedKmh: the judges treat a speed at or below this as stopped.
STOPPED_SPEED_KMH = 1.0
# Timed measure of a task's judge in DrivingScoringSettings (values as set in the Simulator scene):
# elapsed = since the task began, since_stop = since its first stop, until_stop = until its first stop.
ELAPSED_MEASURE = "elapsed"
SINCE_STOP_MEASURE = "since_stop"
UNTIL_STOP_MEASURE = "until_stop"
TASK_TIME_LIMITS = {
    "start": (ELAPSED_MEASURE, 30.0),          # StartTimeLimitSeconds: StartTimeOver
    "hill": (SINCE_STOP_MEASURE, 30.0),        # HillPassTimeLimitSeconds: HillPassTimeOver
    "parking": (ELAPSED_MEASURE, 120.0),       # ParkingTimeLimitSeconds: ParkingTimeOver
    "emergency": (UNTIL_STOP_MEASURE, 2.0),    # EmergencyStopTimeLimitSeconds: EmergencyStopLate
}
COMMAND_STEP_SEPARATOR = "_"


def read_driving_log(path):
    with open(path, newline="", encoding="utf-8-sig") as log_file:
        return list(csv.DictReader(log_file))


def control_input_ranges(feature_names):
    if "brake_applied" in feature_names:
        return dict(CONTROL_INPUT_RANGES, throttle_input=PRE_ANALOG_THROTTLE_RANGE)
    return CONTROL_INPUT_RANGES


def build_section_records(log_rows, feature_names, sample_rate_hz, run_id):
    """Splits the log into consecutive point_number runs and keeps only the checkpoint's features, in order."""
    if not log_rows:
        raise ValueError("Driving log has no samples")
    missing_features = [name for name in feature_names if name not in log_rows[0]]
    if missing_features:
        raise ValueError(f"Driving log is missing checkpoint features: {missing_features}")

    records = []
    previous_sample_time = None
    input_ranges = control_input_ranges(feature_names)
    uses_control_inputs = any(name in input_ranges or name in BINARY_FEATURES for name in feature_names)
    for row in log_rows:
        section_id = int(row[POINT_NUMBER_COLUMN])
        unavailable_features = [name for name in feature_names if row.get(name) is None or not str(row[name]).strip()]
        if unavailable_features:
            raise ValueError(f"Unavailable checkpoint features at section {section_id}: {unavailable_features}")
        if uses_control_inputs:
            try:
                sample_time = float(row["time_s"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Control input samples require numeric time_s") from error
            if not math.isfinite(sample_time) or sample_time < 0:
                raise ValueError("Sample time_s must be finite and nonnegative")
            if previous_sample_time is not None:
                interval = sample_time - previous_sample_time
                if interval <= 0 or abs(interval - 1 / sample_rate_hz) > SAMPLE_TIME_TOLERANCE_SECONDS:
                    raise ValueError("Control input samples have a time gap or do not match the fixed sample rate")
            previous_sample_time = sample_time
        frame = [float(row[name]) for name in feature_names]
        if not all(math.isfinite(value) for value in frame):
            raise ValueError(f"Non-finite feature value at section {section_id}")
        for name, value in zip(feature_names, frame):
            if name in input_ranges:
                minimum, maximum = input_ranges[name]
                if not minimum <= value <= maximum:
                    raise ValueError(f"Control input {name} at section {section_id} must be in [{minimum}, {maximum}]")
            if name in BINARY_FEATURES and value not in (0.0, 1.0):
                raise ValueError(f"{name} at section {section_id} must be 0 or 1")
        if all(name in feature_names for name in GEAR_FEATURES):
            active_gear_count = sum(frame[feature_names.index(name)] for name in GEAR_FEATURES)
            if active_gear_count != 1.0:
                raise ValueError(f"gear one-hot columns at section {section_id} must have exactly one active gear")

        if not records or records[-1]["section_id"] != section_id:
            records.append({"schema_version": 1, "sample_rate_hz": sample_rate_hz, "run_id": run_id,
                            "section_id": section_id, "feature_names": list(feature_names), "features": []})
        records[-1]["features"].append(frame)
    return records


def split_command_step(command):
    """Unity DrivingSectionAction.SplitStep: (lower-case command name, step index or None).

    Only an all-digit suffix after the last separator is a step, so "on_emergency" and "T_TEST" have no step.
    """
    name = command.strip()
    separator_index = name.rfind(COMMAND_STEP_SEPARATOR)
    step_text = name[separator_index + 1:]
    has_step = 0 < separator_index < len(name) - 1 and all("0" <= character <= "9" for character in step_text)
    if not has_step:
        return name.lower(), None
    return name[:separator_index].lower(), int(step_text)


def command_task(command):
    command_name, _ = split_command_step(command)
    task = COMMAND_TASKS.get(command_name)
    if task is None:
        raise ValueError(f"Unknown Unity command {command!r}; add it to COMMAND_TASKS")
    return task


def task_chain_starts(route_sections):
    """(task, point number) -> first point of the command chain that point belongs to.

    Consecutive steps of one command (T_TEST_0, T_TEST_1, ...) on consecutive route points form one chain, so one
    parking course is one task. A command without a step starts its own chain at every point: two left turns on
    neighboring points stay two tasks.
    """
    chain_starts = {}
    previous_steps = {}
    for section in route_sections:
        point_number = section["pointNumber"]
        current_steps = {}
        for command in section["commands"]:
            _, step = split_command_step(command)
            task = command_task(command)
            previous = previous_steps.get(task)
            is_next_step = (step is not None and previous is not None and previous[1] is not None
                            and step == previous[1] + 1)
            chain_starts[(task, point_number)] = chain_starts[(task, previous[0])] if is_next_step else point_number
            current_steps[task] = (point_number, step)
        previous_steps = current_steps
    return chain_starts


def build_task_records(log_rows, feature_names, sample_rate_hz, run_id, route_sections):
    """Data contract v2 records: one per scoring task, holding the frames its Unity section flag marks.

    feature_names are driving log features followed by task features: TASK_DERIVED_FEATURES or, for a checkpoint
    trained before a later one was added, a leading part of it. A frame under two flags (a left turn with an emergency
    stop) belongs to both tasks; a frame under none belongs to the transit record of its point.
    route_sections are section_results.json sections, whose commands chain multi-step tasks.
    """
    first_derived_index = next((index for index, name in enumerate(feature_names) if name in TASK_DERIVED_FEATURES),
                               len(feature_names))
    log_feature_names = list(feature_names[:first_derived_index])
    derived_feature_names = list(feature_names[first_derived_index:])
    is_known_derived_prefix = (len(derived_feature_names) >= len(TASK_FEATURES)
                               and derived_feature_names == list(TASK_DERIVED_FEATURES[:len(derived_feature_names)]))
    if not is_known_derived_prefix:
        raise ValueError(f"Task records need the driving log features followed by {list(TASK_DERIVED_FEATURES)} "
                         f"or its leading part from the task one-hot on")
    required_log_features = ["speed_kmh", *TASK_SECTION_FLAGS.values()]
    missing_features = [name for name in required_log_features if name not in log_feature_names]
    if missing_features:
        raise ValueError(f"Task records need the driving log features {missing_features}")

    point_records = build_section_records(log_rows, log_feature_names, sample_rate_hz, run_id)
    route_points = {section["pointNumber"] for section in route_sections}
    chain_starts = task_chain_starts(route_sections)
    flag_indices = {task: log_feature_names.index(flag) for task, flag in TASK_SECTION_FLAGS.items()}

    # A task is a run of consecutive frames; re-entering a point or a flag that turns on again starts a new task, so
    # the elapsed times never skip the frames in between. The list keeps the tasks in driving order.
    tasks = []
    open_tasks = {}
    frame_index = 0
    for point_record in point_records:
        point_number = point_record["section_id"]
        if point_number not in route_points:
            raise ValueError(f"{run_id}: driving log point {point_number} is not in {SECTION_RESULT_FILE}")
        for frame in point_record["features"]:
            active_tasks = [task for task, index in flag_indices.items() if frame[index] == 1.0]
            for task in active_tasks or [TRANSIT_TASK]:
                chain_key = (task, chain_starts.get((task, point_number), point_number))
                task_frames, last_frame_index = open_tasks.get(chain_key, (None, None))
                if task_frames is None or last_frame_index != frame_index - 1:
                    task_frames = {"task": task, "points": [], "frames": []}
                    tasks.append(task_frames)
                if not task_frames["points"] or task_frames["points"][-1] != point_number:
                    task_frames["points"].append(point_number)
                task_frames["frames"].append(frame)
                open_tasks[chain_key] = (task_frames, frame_index)
            frame_index += 1

    speed_index = log_feature_names.index("speed_kmh")
    records = []
    for task_frames in tasks:
        frames = task_frames["frames"]
        task_one_hot = [1.0 if name == task_frames["task"] else 0.0 for name in TASK_NAMES]
        time_measure, time_limit_seconds = TASK_TIME_LIMITS.get(task_frames["task"], (None, None))
        first_stop_index = next((index for index, frame in enumerate(frames)
                                 if frame[speed_index] <= STOPPED_SPEED_KMH), None)
        features = []
        for index, frame in enumerate(frames):
            elapsed = index / sample_rate_hz
            has_stopped = first_stop_index is not None and index >= first_stop_index
            since_first_stop = (index - first_stop_index) / sample_rate_hz if has_stopped else 0.0
            until_first_stop = first_stop_index / sample_rate_hz if has_stopped else elapsed
            measures = {ELAPSED_MEASURE: elapsed, SINCE_STOP_MEASURE: since_first_stop,
                        UNTIL_STOP_MEASURE: until_first_stop}
            time_limit_ratio = measures[time_measure] / time_limit_seconds if time_measure is not None else 0.0
            derived_values = task_one_hot + [elapsed, since_first_stop, time_limit_ratio]
            features.append(frame + derived_values[:len(derived_feature_names)])
        records.append({"schema_version": TASK_SCHEMA_VERSION, "sample_rate_hz": sample_rate_hz, "run_id": run_id,
                        "task": task_frames["task"], "points": task_frames["points"],
                        "feature_names": list(feature_names), "features": features})
    return records


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as jsonl_file:
        for record in records:
            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize_prediction(prediction, threshold):
    """Adds the labels at or above the threshold; a section without any flagged label is treated as normal.

    threshold is one probability for every label, or a label -> probability mapping (checkpoint thresholds); with a
    mapping the section keeps the thresholds of its judged labels.
    """
    probabilities = prediction["probabilities"]
    is_per_label = isinstance(threshold, dict)
    if is_per_label:
        label_thresholds = {label: threshold[label] for label in probabilities}
    else:
        label_thresholds = dict.fromkeys(probabilities, threshold)
    flagged_labels = [label for label, probability in probabilities.items() if probability >= label_thresholds[label]]
    section_threshold = label_thresholds if is_per_label else threshold
    return dict(prediction, threshold=section_threshold, flagged_labels=flagged_labels, is_normal=not flagged_labels)


def predict_session(session_dir, checkpoint_path, device="auto", threshold=None):
    """threshold None uses the checkpoint's per-label thresholds; a number flags every label at that probability."""
    if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be a finite probability between 0 and 1")

    session_dir = Path(session_dir)
    baseline = LSTMBaseline.load(checkpoint_path, device=device)
    # The checkpoint schema fixes feature order and sample rate for inference.
    schema = baseline.schema
    if threshold is None:
        threshold = baseline.label_thresholds

    section_results = json.loads((session_dir / SECTION_RESULT_FILE).read_text(encoding="utf-8-sig"))
    recorded_rate_hz = section_results["sampleRateHz"]
    if type(recorded_rate_hz) not in (int, float) or not math.isfinite(recorded_rate_hz) or recorded_rate_hz <= 0:
        raise ValueError("Session sample rate must be finite and positive")
    if abs(recorded_rate_hz - schema["sample_rate_hz"]) > SAMPLE_RATE_TOLERANCE_HZ:
        raise ValueError(f"Session sample rate {recorded_rate_hz} Hz does not match checkpoint {schema['sample_rate_hz']} Hz")

    log_rows = read_driving_log(session_dir / DRIVING_LOG_FILE)
    if schema["schema_version"] == TASK_SCHEMA_VERSION:
        records = build_task_records(log_rows, schema["feature_names"], schema["sample_rate_hz"], session_dir.name,
                                     section_results["sections"])
    else:
        records = build_section_records(log_rows, schema["feature_names"], schema["sample_rate_hz"],
                                        run_id=session_dir.name)
    record_path = session_dir / SECTION_RECORD_FILE
    write_jsonl(record_path, records)

    predictions = [summarize_prediction(prediction, threshold) for prediction in baseline.predict(record_path)]
    result = {"run_id": session_dir.name, "label_names": schema["label_names"], "threshold": threshold,
              "sections": predictions}
    (session_dir / PREDICTION_FILE).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict improvement labels for each section of a Unity session")
    parser.add_argument("session_dir", help="Session folder exported by ReportManager")
    parser.add_argument("--checkpoint", required=True, help="LSTM checkpoint (.pt) saved by LSTMBaseline")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Probability at or above which every label is flagged; "
                             "default: the per-label thresholds chosen on val and saved in the checkpoint")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = predict_session(args.session_dir, args.checkpoint, args.device, args.threshold)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
