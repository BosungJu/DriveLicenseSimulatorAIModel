import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from src import report
from src.baseline import attach_label_masks, load_records, train, validate_label_sections
from src.deduction_labels import (COURSE_WIDE_LABELS, DISQUALIFYING_REASONS, OBS_LABEL_FILE, OBS_REPORT_DIR,
                                  TASK_DISQUALIFIABLE_LABELS, TASK_LABEL_NAMES, TASK_REASON_LABELS,
                                  TASK_UNOBSERVABLE_REASONS, TASK_UNIT, build_dataset, label_session)
from src.session_predict import (DRIVING_LOG_FILE, SECTION_FEATURES, SECTION_RESULT_FILE, TASK_DERIVED_FEATURES,
                                 TASK_FEATURES, TASK_SCHEMA_VERSION, build_task_records, predict_session,
                                 split_command_step)
from tests.test_deduction_labels import SCORE_SHEET_PATH, read_unity_deduction_reasons

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE_HZ = 50
LOG_FEATURES = ["speed_kmh", *SECTION_FEATURES]
TASK_RECORD_FEATURES = LOG_FEATURES + list(TASK_DERIVED_FEATURES)

# Route of one course: (point number, commands, active section flags, frame speeds in km/h).
# Point 3 ends the hill with a left turn, point 4 runs a left turn and an emergency stop together, the parking course
# spans points 5 and 6 and exits on point 7, and point 9 is the approach to the finish point 10, which has no samples.
COURSE = [
    (0, ["start"], ["section_start"], [0.0, 2.0]),
    (1, ["hill_0"], [], [10.0, 10.0]),
    (2, ["hill_1"], ["section_hill_stop"], [5.0, 0.5, 0.0, 3.0]),
    (3, ["hill_2", "left"], ["section_left_turn"], [8.0, 8.0]),
    (4, ["left", "on_emergency"], ["section_left_turn", "section_emergency"], [9.0, 9.0]),
    (5, ["T_TEST_0"], ["section_parking"], [4.0, 4.0]),
    (6, ["T_TEST_1"], ["section_parking"], [0.0, 0.0]),
    (7, ["T_TEST_2", "left"], ["section_left_turn"], [6.0, 6.0]),
    (8, ["fast_0"], ["section_acceleration"], [25.0, 25.0]),
    (9, ["fast_1"], ["section_finish_approach"], [15.0, 15.0]),
    (10, ["end"], [], []),
]


#region Test Helpers

def route_sections(course=COURSE):
    return [{"pointNumber": point, "instructionText": " | ".join(commands), "commands": commands,
             "sampleCount": len(speeds)} for point, commands, _, speeds in course]


def log_rows(course=COURSE):
    rows = []
    for point, _, flags, speeds in course:
        for speed in speeds:
            row = {"time_s": f"{len(rows) / SAMPLE_RATE_HZ:.3f}", "point_number": str(point), "heading_deg": "0",
                   "pos_x": "0", "pos_z": "0", "speed_kmh": str(speed)}
            row.update({flag: "1" if flag in flags else "0" for flag in SECTION_FEATURES})
            rows.append(row)
    return rows


def deduction(point_number, command, reason, is_disqualification=False):
    return {"pointNumber": point_number, "command": command, "reason": reason, "points": 5,
            "isDisqualification": is_disqualification}


def section_results(deductions, course=COURSE):
    return {"score": 100, "maxScore": 100, "passingScore": 80, "totalDeduction": 0, "isPassed": True,
            "isDisqualified": False, "recordedSeconds": 1.0, "sampleRateHz": float(SAMPLE_RATE_HZ),
            "sections": route_sections(course), "deductions": deductions}


def write_task_session(session_dir, deductions, course=COURSE):
    session_dir.mkdir(parents=True)
    (session_dir / SECTION_RESULT_FILE).write_text(json.dumps(section_results(deductions, course)), encoding="utf-8")
    rows = log_rows(course)
    columns = list(rows[0])
    lines = [",".join(columns)] + [",".join(row[column] for column in columns) for row in rows]
    (session_dir / DRIVING_LOG_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def task_keys(records):
    return [(record["task"], record["points"]) for record in records]


def labels_of(record):
    return {name for name, value in zip(record["label_names"], record["labels"]) if value}


def task_schema():
    """schema.task.json narrowed to the features the test driving logs carry."""
    schema = json.loads((PROJECT_ROOT / "res" / "schema.task.json").read_text(encoding="utf-8"))
    schema["feature_names"] = TASK_RECORD_FEATURES
    schema["continuous_features"] = ["speed_kmh", "task_elapsed_s", "since_first_stop_s"]
    return schema

#endregion


class SplitCommandStepTests(unittest.TestCase):
    def test_SplitCommandStep_MatchesUnitySplitStep(self):
        self.assertEqual(split_command_step("T_TEST_2"), ("t_test", 2))
        self.assertEqual(split_command_step(" hill_0 "), ("hill", 0))
        self.assertEqual(split_command_step("on_emergency"), ("on_emergency", None))
        self.assertEqual(split_command_step("T_TEST"), ("t_test", None))
        self.assertEqual(split_command_step("fast_"), ("fast_", None))


class BuildTaskRecordsTests(unittest.TestCase):
    def build(self, course=COURSE):
        return build_task_records(log_rows(course), TASK_RECORD_FEATURES, SAMPLE_RATE_HZ, "run", route_sections(course))

    #region Normal Cases

    def test_Build_Course_OneRecordPerTaskInDrivingOrder(self):
        records = self.build()

        self.assertEqual(task_keys(records), [
            ("start", [0]), ("transit", [1]), ("hill", [2]), ("left_turn", [3]), ("emergency", [4]),
            ("left_turn", [4]), ("parking", [5, 6]), ("left_turn", [7]), ("acceleration", [8]),
            ("finish_approach", [9]),
        ])
        self.assertTrue(all(record["schema_version"] == TASK_SCHEMA_VERSION for record in records))

    def test_Build_SharedFlagPoint_PutsFramesInBothTasks(self):
        records = self.build()
        emergency, left_turn = records[4], records[5]

        self.assertEqual(emergency["features"][0][:len(LOG_FEATURES)], left_turn["features"][0][:len(LOG_FEATURES)])
        self.assertEqual(len(emergency["features"]), 2)

    def test_Build_TaskFeatures_OneHotTaskAndElapsedSinceStart(self):
        parking = self.build()[6]
        task_index = TASK_RECORD_FEATURES.index
        frames = parking["features"]

        self.assertEqual(len(frames), 4)
        self.assertTrue(all(frame[task_index("task_parking")] == 1.0 for frame in frames))
        self.assertEqual(sum(frames[0][task_index(name)] for name in TASK_FEATURES), 1.0)
        self.assertEqual([frame[task_index("task_elapsed_s")] for frame in frames], [0.0, 0.02, 0.04, 0.06])

    def test_Build_SinceFirstStop_CountsFromFirstFrameAtStoppedSpeed(self):
        hill = self.build()[2]
        since_stop_index = TASK_RECORD_FEATURES.index("since_first_stop_s")

        # Speeds 5, 0.5, 0, 3: the 0.5 km/h frame is the first at or below the 1 km/h stopped speed.
        self.assertEqual([frame[since_stop_index] for frame in hill["features"]], [0.0, 0.0, 0.02, 0.04])

    def test_Build_TimeLimitRatio_DividesEachTimedMeasureByItsUnityLimit(self):
        records = {record["task"]: record for record in self.build()}
        ratio_index = TASK_RECORD_FEATURES.index("time_limit_ratio")

        def ratios(task):
            return [round(frame[ratio_index], 6) for frame in records[task]["features"]]

        self.assertEqual(ratios("start"), [0.0, round(0.02 / 30, 6)])                          # elapsed / 30 s
        self.assertEqual(ratios("hill"), [0.0, 0.0, round(0.02 / 30, 6), round(0.04 / 30, 6)])  # since stop / 30 s
        self.assertEqual(ratios("parking"), [round(index * 0.02 / 120, 6) for index in range(4)])  # elapsed / 120 s
        self.assertEqual(ratios("emergency"), [0.0, 0.01])                                   # never stops: elapsed / 2 s
        self.assertEqual(ratios("acceleration"), [0.0, 0.0])                                 # no time limit

    def test_Build_EmergencyStop_FreezesRatioAtTheTimeToStop(self):
        course = [(4, ["on_emergency"], ["section_emergency"], [9.0, 0.5, 0.0])]
        ratio_index = TASK_RECORD_FEATURES.index("time_limit_ratio")

        emergency = self.build(course)[0]

        self.assertEqual([frame[ratio_index] for frame in emergency["features"]], [0.0, 0.01, 0.01])

    def test_Build_FeatureNamesWithEarlierTaskFeatures_ComputesOnlyThose(self):
        # A checkpoint trained before time_limit_ratio lists the task features without it.
        feature_names = TASK_RECORD_FEATURES[:-1]

        records = build_task_records(log_rows(), feature_names, SAMPLE_RATE_HZ, "run", route_sections())

        self.assertTrue(all(len(frame) == len(feature_names) for record in records for frame in record["features"]))
        self.assertEqual(records[0]["feature_names"], feature_names)

    def test_Build_NoStop_KeepsSinceFirstStopAtZero(self):
        acceleration = self.build()[8]
        since_stop_index = TASK_RECORD_FEATURES.index("since_first_stop_s")

        self.assertEqual([frame[since_stop_index] for frame in acceleration["features"]], [0.0, 0.0])

    def test_Build_NeighboringStepCommandsOfDifferentCourses_AreSeparateTasks(self):
        course = [
            (0, ["T_TEST_0"], ["section_parking"], [1.0]),
            (1, ["T_TEST_0"], ["section_parking"], [1.0]),
        ]

        records = self.build(course)

        self.assertEqual(task_keys(records), [("parking", [0]), ("parking", [1])])

    def test_Build_PointReentered_StartsNewTaskWithoutTheGap(self):
        course = [
            (4, ["left"], ["section_left_turn"], [9.0, 9.0]),
            (5, ["signal"], ["section_signal"], [9.0]),
            (4, ["left"], ["section_left_turn"], [0.0]),
        ]
        sections = route_sections(course[:2])

        records = build_task_records(log_rows(course), TASK_RECORD_FEATURES, SAMPLE_RATE_HZ, "run", sections)
        elapsed_index = TASK_RECORD_FEATURES.index("task_elapsed_s")

        self.assertEqual(task_keys(records), [("left_turn", [4]), ("signal", [5]), ("left_turn", [4])])
        self.assertEqual([frame[elapsed_index] for frame in records[2]["features"]], [0.0])

    #endregion

    #region Failure Cases

    def test_Build_UnknownCommand_Fails(self):
        course = [(0, ["drift"], [], [1.0])]

        with self.assertRaisesRegex(ValueError, "Unknown Unity command 'drift'"):
            self.build(course)

    def test_Build_FeatureNamesWithoutTaskFeaturesAtEnd_Fails(self):
        with self.assertRaisesRegex(ValueError, "followed by"):
            build_task_records(log_rows(), LOG_FEATURES, SAMPLE_RATE_HZ, "run", route_sections())

    def test_Build_LogWithoutSectionFlags_Fails(self):
        with self.assertRaisesRegex(ValueError, "section_start"):
            build_task_records(log_rows(), ["speed_kmh", *TASK_DERIVED_FEATURES], SAMPLE_RATE_HZ, "run",
                               route_sections())

    #endregion


class TaskLabelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def label(self, deductions, name="session"):
        write_task_session(self.root / name, deductions)
        return label_session(self.root / name, unit=TASK_UNIT)

    #region Normal Cases

    def test_LabelSession_TaskDeductions_GoToTheCommandsTask(self):
        records, masked, unrecorded = self.label([
            deduction(0, "start", "StartSignalMissing"),
            deduction(2, "hill", "HillRollback"),
            deduction(4, "on_emergency", "EmergencyHazardLate"),
            deduction(8, "fast", "AccelerationTooSlow"),
        ])
        labels = {(record["task"], record["points"][0]): labels_of(record) for record in records}

        self.assertEqual(labels[("start", 0)], {"turn_signal_missing"})
        self.assertEqual(labels[("hill", 2)], {"hill_rollback"})
        self.assertEqual(labels[("emergency", 4)], {"hazard_light_error"})
        self.assertEqual(labels[("left_turn", 4)], set())
        self.assertEqual(labels[("acceleration", 8)], {"insufficient_acceleration"})
        self.assertEqual((masked, unrecorded), (0, 0))

    def test_LabelSession_CourseWideDeduction_GoesToEveryTaskOnThePoint(self):
        records, _, _ = self.label([deduction(4, "left", "OverSpeed")])

        speeding_tasks = [record["task"] for record in records if "over_speed" in labels_of(record)]

        self.assertEqual(speeding_tasks, ["emergency", "left_turn"])

    def test_LabelSession_ParkingCourseReasons_AreObservableOnTheParkingTask(self):
        records, _, _ = self.label([
            deduction(6, "T_TEST", "ParkingBrakeNotApplied"),
            deduction(6, "T_TEST", "ParkingTimeOver"),
            deduction(5, "T_TEST_0", "ParkingLineTouch"),
        ])
        parking = next(record for record in records if record["task"] == "parking")

        self.assertEqual(labels_of(parking), {"parking_brake_missing", "section_time_over"})
        self.assertEqual(sum(len(labels_of(record)) for record in records), 2)

    def test_LabelSession_FinishSignalMissing_GoesToTheFinishApproachTask(self):
        records, _, unrecorded = self.label([deduction(10, "end", "FinishSignalMissing")])
        finish_approach = next(record for record in records if record["task"] == "finish_approach")

        self.assertEqual(labels_of(finish_approach), {"turn_signal_missing"})
        self.assertEqual(unrecorded, 0)

    #endregion

    #region Boundary Cases

    def test_LabelSession_Disqualification_UnjudgesZerosOfTasksReachingIt(self):
        records, masked, _ = self.label([
            deduction(2, "hill", "HillRollback"),
            deduction(2, "hill", "HillRollbackOver", is_disqualification=True),
        ])
        by_task = {(record["task"], record["points"][0]): record for record in records}

        self.assertNotIn("unjudged_labels", by_task[("start", 0)])
        self.assertNotIn("unjudged_labels", by_task[("transit", 1)])
        self.assertEqual(by_task[("hill", 2)]["unjudged_labels"],
                         [label for label in TASK_DISQUALIFIABLE_LABELS if label != "hill_rollback"])
        self.assertEqual(by_task[("acceleration", 8)]["unjudged_labels"], TASK_DISQUALIFIABLE_LABELS)
        self.assertEqual(masked, len(records) - 2)

    def test_LabelSession_DeductionWithoutItsTaskOnThePoint_CountsUnrecorded(self):
        records, _, unrecorded = self.label([deduction(9, "right", "TurnSignalMissing")])

        self.assertEqual(sum(len(labels_of(record)) for record in records), 0)
        self.assertEqual(unrecorded, 1)

    def test_LabelSession_ObsRun_KeepsTasksStartingInScope(self):
        run_dir = self.root / "obs-run"
        write_task_session(run_dir / OBS_REPORT_DIR, [deduction(4, "on_emergency", "EmergencyStopLate")])
        (run_dir / OBS_LABEL_FILE).write_text(json.dumps({"scope": [4, 5]}), encoding="utf-8")

        records, _, _ = label_session(run_dir, unit=TASK_UNIT)

        self.assertEqual(task_keys(records), [("emergency", [4]), ("left_turn", [4])])
        self.assertTrue(all(record["run_id"] == "obs-run" for record in records))
        self.assertEqual(labels_of(records[0]), {"stop_failure"})

    def test_LabelSession_ObsScopeStartingInsideATask_CountsItsDeductionUnrecorded(self):
        # The parking task starts at 5, before the scope, so its point-6 deduction has no record in the output.
        run_dir = self.root / "obs-run"
        write_task_session(run_dir / OBS_REPORT_DIR, [deduction(6, "T_TEST", "ParkingBrakeNotApplied")])
        (run_dir / OBS_LABEL_FILE).write_text(json.dumps({"scope": [6, 8]}), encoding="utf-8")

        records, _, unrecorded = label_session(run_dir, unit=TASK_UNIT)

        self.assertEqual(task_keys(records), [("left_turn", [7])])
        self.assertEqual(unrecorded, 1)

    #endregion

    #region Failure Cases

    def test_LabelSession_UnknownReason_Fails(self):
        with self.assertRaisesRegex(ValueError, "Unknown deduction reason"):
            self.label([deduction(0, "start", "Drifting")])

    def test_LabelSession_TaskDeductionOnReenteredPoint_FailsAsAmbiguous(self):
        # Deductions carry no time, so a left turn deducted on a point driven twice cannot be given to one visit.
        course = [
            (4, ["left"], ["section_left_turn"], [9.0]),
            (5, ["signal"], ["section_signal"], [9.0]),
            (4, ["left"], ["section_left_turn"], [9.0]),
        ]
        session_dir = self.root / "reentered"
        write_task_session(session_dir, [deduction(4, "left", "TurnSignalMissing")], course)
        results = section_results([deduction(4, "left", "TurnSignalMissing")], course[:2])
        (session_dir / SECTION_RESULT_FILE).write_text(json.dumps(results), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "matches 2 task records"):
            label_session(session_dir, unit=TASK_UNIT)

    #endregion


class TaskTableTests(unittest.TestCase):
    def test_TaskLabelTables_EveryUnityReason_IsLabeledOrExcludedExactlyOnce(self):
        if not SCORE_SHEET_PATH.is_file():
            self.skipTest(f"Unity DrivingScoreSheet.cs not found at {SCORE_SHEET_PATH}")
        unity_reasons = set(read_unity_deduction_reasons())

        self.assertEqual(set(TASK_REASON_LABELS) | set(TASK_UNOBSERVABLE_REASONS), unity_reasons)
        self.assertFalse(set(TASK_REASON_LABELS) & set(TASK_UNOBSERVABLE_REASONS))

    def test_TaskDisqualifiableLabels_FollowDisqualifyingReasons(self):
        expected = [label for label in TASK_LABEL_NAMES
                    if any(TASK_REASON_LABELS.get(reason) == label for reason in DISQUALIFYING_REASONS)]

        self.assertEqual(TASK_DISQUALIFIABLE_LABELS, expected)

    def test_TaskSchema_MatchesTaskRecordsAndLabels(self):
        task_schema_file = json.loads((PROJECT_ROOT / "res" / "schema.task.json").read_text(encoding="utf-8"))
        point_schema = json.loads((PROJECT_ROOT / "res" / "schema.example.json").read_text(encoding="utf-8"))

        self.assertEqual(task_schema_file["schema_version"], TASK_SCHEMA_VERSION)
        self.assertEqual(task_schema_file["feature_names"],
                         point_schema["feature_names"] + list(TASK_DERIVED_FEATURES))
        self.assertEqual(task_schema_file["label_names"], TASK_LABEL_NAMES)
        self.assertEqual(task_schema_file["section_features"], list(TASK_FEATURES))
        self.assertEqual({label for label, tasks in task_schema_file["label_sections"].items() if tasks == "all"},
                         set(COURSE_WIDE_LABELS))
        _, label_section_indices = validate_label_sections(task_schema_file)
        self.assertEqual(len(label_section_indices), len(TASK_LABEL_NAMES))

    def test_ReportInstructions_DescribeEveryTaskLabel(self):
        for label_name in TASK_LABEL_NAMES:
            with self.subTest(label=label_name):
                self.assertIn(f"- {label_name}:", report.REPORT_INSTRUCTIONS)


class TaskDatasetTrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def build_task_dataset(self, session_count=5):
        for index in range(session_count):
            deductions = [deduction(2, "hill", "HillRollback")] if index % 2 else []
            write_task_session(self.root / "sessions" / f"session-{index}", deductions)
        data_path = self.root / "tasks.jsonl"
        build_dataset([self.root / "sessions"], data_path, val_ratio=0.2, test_ratio=0.2, unit=TASK_UNIT)
        return data_path

    def test_LoadRecords_TaskSchema_MasksLabelsByTask(self):
        data_path = self.build_task_dataset()
        schema = task_schema()

        records = load_records(data_path, schema["feature_names"], schema["label_names"],
                               sample_rate_hz=SAMPLE_RATE_HZ, schema_version=TASK_SCHEMA_VERSION)
        attach_label_masks(records, schema)
        judged_by_task = {record["task"]: {name for name, judged in zip(schema["label_names"],
                                                                         record["label_mask"].tolist()) if judged}
                          for record in records}

        self.assertEqual(judged_by_task["transit"], set(COURSE_WIDE_LABELS))
        self.assertEqual(judged_by_task["hill"], {"stop_failure", "hill_rollback", "section_time_over"}
                         | set(COURSE_WIDE_LABELS))
        self.assertEqual(judged_by_task["parking"], {"section_time_over", "parking_brake_missing"}
                         | set(COURSE_WIDE_LABELS))

    def test_LoadRecords_PointRecordsUnderTaskSchema_Fails(self):
        data_path = self.build_task_dataset()
        schema = task_schema()

        with self.assertRaisesRegex(ValueError, "schema version"):
            load_records(data_path, schema["feature_names"], schema["label_names"], sample_rate_hz=SAMPLE_RATE_HZ)

    def test_TrainAndPredictSession_TaskSchema_ReportsTasksAndPoints(self):
        data_path = self.build_task_dataset()
        schema_path = self.root / "schema.json"
        schema_path.write_text(json.dumps(task_schema()), encoding="utf-8")
        args = argparse.Namespace(data=str(data_path), schema=str(schema_path), output=str(self.root / "task.pt"),
                                  seed=3, hidden_size=4, learning_rate=0.05, epochs=2, batch_size=8, device="cpu")
        with contextlib.redirect_stdout(io.StringIO()):
            train(args)

        result = predict_session(self.root / "sessions" / "session-0", args.output, device="cpu", threshold=0.5)

        self.assertEqual(task_keys(result["sections"])[:3], [("start", [0]), ("transit", [1]), ("hill", [2])])
        self.assertEqual(set(result["sections"][1]["probabilities"]), set(COURSE_WIDE_LABELS))


class TaskReportInputTests(unittest.TestCase):
    def prediction(self, task, points, probabilities, flagged_labels):
        return {"task": task, "points": points, "probabilities": probabilities, "flagged_labels": flagged_labels,
                "threshold": 0.5}

    def test_BuildReportInput_TaskPredictions_MergeAtTheirFirstPoint(self):
        predictions = {"sections": [
            self.prediction("emergency", [4], {"over_speed": 0.2, "stop_failure": 0.7}, ["stop_failure"]),
            self.prediction("left_turn", [4], {"over_speed": 0.6, "turn_signal_missing": 0.1}, ["over_speed"]),
            self.prediction("parking", [5, 6], {"parking_brake_missing": 0.9}, ["parking_brake_missing"]),
        ]}

        report_input = report.build_report_input(section_results([]), predictions)
        analyses = {section["point_number"]: section["ai_analysis"] for section in report_input["sections"]}

        self.assertEqual(analyses[4]["probabilities"],
                         {"over_speed": 0.6, "stop_failure": 0.7, "turn_signal_missing": 0.1})
        self.assertEqual(analyses[4]["flagged_labels"], ["stop_failure", "over_speed"])
        self.assertEqual(analyses[5]["flagged_labels"], ["parking_brake_missing"])
        self.assertIsNone(analyses[6])
        self.assertIsNone(analyses[0])


if __name__ == "__main__":
    unittest.main()
