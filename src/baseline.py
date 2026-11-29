"""Section-level LSTM training and inference on CPU or CUDA. See docs/lstm-baseline.md."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import copy
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
import warnings

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from .model import POOLING_MODES, SectionLSTM
else:
    from model import POOLING_MODES, SectionLSTM

# Training progress; the CLI shows it on stderr, library callers enable it with logging configuration.
LOGGER = logging.getLogger("drive_lstm")
MIN_FEATURE_STD = 1e-6
AUGMENTATION_SEED_OFFSET = 1_000_003
MIN_AUGMENTATION_APPLY_RATE = 0.1
# Probability at or above which a label is flagged when no tuned threshold exists.
DEFAULT_LABEL_THRESHOLD = 0.5
# Range a val-tuned threshold may take. A cut near 0 flags sections the model itself calls negative, and a cut near 1
# flags almost nothing; with a few val sessions either one fits those sessions rather than new data.
MIN_TUNED_LABEL_THRESHOLD = 0.1
MAX_TUNED_LABEL_THRESHOLD = 0.9
# Judged val positives a label needs before its threshold is tuned; fewer positives decide the cut by one or two samples.
MIN_TUNED_POSITIVE_COUNT = 3
# Batches between running train BCE lines inside an epoch; 0 logs only the per-epoch summary.
DEFAULT_LOG_EVERY_BATCHES = 20
# Train batches built ahead on a background thread while the device trains on the current one.
TRAIN_BATCH_PREFETCH_COUNT = 2
# Required augmentation settings; augmented_copies is optional.
AUGMENTATION_KEYS = frozenset({"probability", "features"})
# Per-feature on_violation: drop the feature's whole candidate (default), or keep only the violating frames original.
REJECT_FEATURE = "reject_feature"
KEEP_FRAME = "keep_frame"
VIOLATION_POLICIES = (REJECT_FEATURE, KEEP_FRAME)
# rejected_* count feature candidates; kept_frames counts frames left original under keep_frame.
AUGMENTATION_STAT_KEYS = ("attempted", "applied", "unchanged", "skipped", "rejected_bounds", "rejected_threshold", "kept_frames")
# Smoothed noise is solved in blocks whose largest weight decay^-L stays below this, keeping float64 sums accurate.
MAX_BLOCK_GROWTH = 1e6
MAX_NOISE_BLOCK_LENGTH = 256
# label_sections value of a label the scorer judges in every section (course-wide rules such as the speed limit).
ALL_SECTIONS = "all"
# Data contracts: v1 records are route point sections, v2 records are scoring tasks (session_predict.py). Both share
# the record layout, so a v2 schema names its task_* one-hot features as section_features.
SUPPORTED_SCHEMA_VERSIONS = (1, 2)
# Section features are 0/1 flags; a section is of that kind when the flag is on in any frame.
SECTION_ACTIVE_THRESHOLD = 0.5


def validate_label_sections(schema):
    """Returns the section feature names of the schema and, per label, the feature indices it is judged in.

    Both are None without label_sections, so every label is judged in every section (schemas before this key).
    A label entry of None means the label is judged in every section.
    """
    label_sections = schema.get("label_sections")
    if label_sections is None:
        if "section_features" in schema:
            raise ValueError("section_features requires label_sections")
        return None, None
    feature_names = schema["feature_names"]
    section_features = schema.get("section_features")
    if not isinstance(section_features, list) or not section_features or len(set(section_features)) != len(section_features) \
            or any(name not in feature_names for name in section_features):
        raise ValueError("label_sections requires section_features: a nonempty list of unique feature names")
    if any(name in schema.get("continuous_features", []) for name in section_features):
        raise ValueError("section_features must be 0/1 flags, not continuous features")
    if not isinstance(label_sections, dict) or set(label_sections) != set(schema["label_names"]):
        raise ValueError("label_sections must map every label name to \"all\" or its section features")
    label_section_indices = []
    for label_name in schema["label_names"]:
        sections = label_sections[label_name]
        if sections == ALL_SECTIONS:
            label_section_indices.append(None)
            continue
        if not isinstance(sections, list) or not sections or len(set(sections)) != len(sections) \
                or any(name not in section_features for name in sections):
            raise ValueError(f"label_sections[{label_name!r}] must be \"all\" or a nonempty list of section_features")
        label_section_indices.append([feature_names.index(name) for name in sections])
    return list(section_features), label_section_indices


def section_feature_indices(schema):
    """Section feature name -> feature index for per_section metrics, or None when the schema has no section kinds."""
    section_features, _ = validate_label_sections(schema)
    if section_features is None:
        return None
    return {name: schema["feature_names"].index(name) for name in section_features}


def attach_label_masks(records, schema):
    """Adds label_mask: 1 where the label is judged in the record's section, 0 where the scorer never judges it.

    The deduction labels write 0 for unjudged labels too, but that 0 is not an observed negative,
    so masked entries are left out of the loss, the metrics and the predictions.
    A labeled record's unjudged_labels (record_label_mask) also masks labels its section judges but did not record.
    """
    _, label_section_indices = validate_label_sections(schema)
    label_count = len(schema["label_names"])
    for record in records:
        if label_section_indices is None:
            section_mask = torch.ones(label_count)
        else:
            active_features = record["features"].max(0).values > SECTION_ACTIVE_THRESHOLD
            section_mask = torch.tensor([1.0 if indices is None else float(active_features[indices].any().item())
                                         for indices in label_section_indices])
        record["label_mask"] = section_mask * record.get("record_label_mask", torch.ones(label_count))
    return records


def is_section_active(record, feature_index):
    return record["features"][:, feature_index].max().item() > SECTION_ACTIVE_THRESHOLD


def validate_augmentation(config, schema):
    if config is None:
        return None
    if not isinstance(config, dict) or not AUGMENTATION_KEYS <= set(config) <= AUGMENTATION_KEYS | {"augmented_copies"}:
        raise ValueError("Augmentation requires probability and features, and allows only augmented_copies besides")
    probability = config["probability"]
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Augmentation probability must be between 0 and 1")
    if "augmented_copies" in config:
        augmented_copies = config["augmented_copies"]
        if type(augmented_copies) is not int or augmented_copies <= 0:
            raise ValueError("Augmentation augmented_copies must be a positive integer")
    continuous_features = schema.get("continuous_features", [])
    if not isinstance(continuous_features, list) or any(name not in schema["feature_names"] for name in continuous_features):
        raise ValueError("Schema continuous_features must list known feature names")
    features = config["features"]
    if not isinstance(features, dict) or not features:
        raise ValueError("Augmentation features must be a nonempty object")
    required = {"bias_max", "noise_max", "smoothing", "min", "max", "protected_values"}
    for name, settings in features.items():
        if name not in continuous_features:
            raise ValueError(f"Augmented feature {name!r} must be declared continuous in schema")
        if not isinstance(settings, dict) or not required <= set(settings) <= required | {"fixed_values", "on_violation"}:
            raise ValueError(f"Augmentation {name!r} requires {sorted(required)} and allows only fixed_values and on_violation besides")
        if settings.get("on_violation", REJECT_FEATURE) not in VIOLATION_POLICIES:
            raise ValueError(f"Augmentation {name!r}.on_violation must be one of {list(VIOLATION_POLICIES)}")
        fixed_values = settings.get("fixed_values", [])
        if not isinstance(fixed_values, list) or any(type(value) not in (int, float) or not math.isfinite(value) for value in fixed_values):
            raise ValueError(f"Augmentation {name!r}.fixed_values must be a list of finite numbers")
        for key in required - {"protected_values"}:
            value = settings[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Augmentation {name!r}.{key} must be finite numeric")
        if settings["bias_max"] < 0 or settings["noise_max"] < 0:
            raise ValueError("Bias/noise maximum must be nonnegative")
        if not 0 < settings["smoothing"] <= 1 or settings["min"] >= settings["max"]:
            raise ValueError("Smoothing must be in (0, 1]; min must be smaller than max")
        thresholds = settings["protected_values"]
        if not isinstance(thresholds, list) or any(type(value) not in (int, float) or not math.isfinite(value) for value in thresholds):
            raise ValueError("Protected values must be a list of finite thresholds")
    return copy.deepcopy(config)


def validate_augmentation_bounds(features, feature_names, config):
    for name, settings in config["features"].items():
        original = features[:, feature_names.index(name)]
        if ((original < settings["min"]) | (original > settings["max"])).any():
            raise ValueError(f"Original feature {name!r} exceeds configured bounds")


def smoothed_noise(innovations, smoothing):
    """noise[0] = innovations[0]; noise[t] = (1 - smoothing) * noise[t - 1] + smoothing * innovations[t].

    Solved in blocks: inside a block of length L starting after carry c,
    noise[k] = decay^(k+1) * c + smoothing * sum_j decay^(k-j) * innovations[j], computed with one cumulative sum.
    The block length keeps decay^-L below MAX_BLOCK_GROWTH so float64 keeps the sum accurate.
    """
    if smoothing == 1:
        return innovations.clone()

    decay = 1.0 - smoothing
    block_length = max(1, min(MAX_NOISE_BLOCK_LENGTH, int(math.log(MAX_BLOCK_GROWTH) / -math.log(decay))))
    noise = torch.empty(len(innovations), dtype=torch.float64)
    noise[0] = innovations[0].item()
    scaled_innovations = innovations.to(torch.float64) * smoothing
    offsets = torch.arange(block_length, dtype=torch.float64)
    growth = decay ** -offsets
    carry = noise[0].item()
    for block_start in range(1, len(innovations), block_length):
        block = scaled_innovations[block_start:block_start + block_length]
        block_offsets = offsets[:len(block)]
        weighted_sum = torch.cumsum(block * growth[:len(block)], 0) * decay ** block_offsets
        block_noise = decay ** (block_offsets + 1) * carry + weighted_sum
        noise[block_start:block_start + len(block)] = block_noise
        carry = block_noise[-1].item()
    return noise.to(innovations.dtype)


def augment_features(features, feature_names, config, generator, stats=None):
    augmented = features.clone()
    validate_augmentation_bounds(features, feature_names, config)
    if torch.rand((), generator=generator).item() >= config["probability"]:
        if stats is not None:
            for counts in stats.values():
                counts["skipped"] += 1
        return augmented
    for name, settings in config["features"].items():
        counts = stats[name] if stats is not None else None
        if counts is not None:
            counts["attempted"] += 1
        index = feature_names.index(name)
        original = features[:, index]
        bias = (torch.rand((), generator=generator) * 2 - 1) * settings["bias_max"]
        innovations = (torch.rand(len(original), generator=generator) * 2 - 1) * settings["noise_max"]
        noise = smoothed_noise(innovations, settings["smoothing"])
        candidate = original + bias + noise
        fixed_values = settings.get("fixed_values")
        if fixed_values:
            # Rest and saturation states (stopped, pedal released or floored, full lock) keep their exact value.
            is_fixed_frame = torch.isin(original, torch.tensor(fixed_values, dtype=original.dtype))
            candidate = torch.where(is_fixed_frame, original, candidate)
        if not torch.isfinite(candidate).all():
            raise ValueError(f"Augmentation overflow for feature {name!r}")
        is_out_of_bounds = (candidate < settings["min"]) | (candidate > settings["max"])
        # Keep each frame's relation to configured decision boundaries, including equality.
        is_crossing_frame = torch.zeros_like(is_out_of_bounds)
        for threshold in settings["protected_values"]:
            is_crossing_frame |= ((original < threshold) != (candidate < threshold)) | ((original > threshold) != (candidate > threshold))
        if settings.get("on_violation", REJECT_FEATURE) == KEEP_FRAME:
            # Violating frames keep their original value, so bounds and boundary relations hold frame by frame.
            is_violating_frame = is_out_of_bounds | is_crossing_frame
            candidate = torch.where(is_violating_frame, original, candidate)
            if counts is not None:
                counts["kept_frames"] += int(is_violating_frame.sum().item())
        elif is_out_of_bounds.any():
            if counts is not None:
                counts["rejected_bounds"] += 1
            continue
        elif is_crossing_frame.any():
            if counts is not None:
                counts["rejected_threshold"] += 1
            continue
        augmented[:, index] = candidate
        if counts is not None:
            counts["unchanged" if torch.equal(original, candidate) else "applied"] += 1
    return augmented


def load_records(path, feature_names, label_names, labeled=True, sample_rate_hz=50.0, data_bytes=None,
                 schema_version=1):
    records = []
    run_splits = {}
    driver_splits = {}
    if data_bytes is None:
        data_bytes = Path(path).read_bytes()
    source = data_bytes.decode("utf-8").splitlines()
    for line_number, line in enumerate(source, 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number}: expected a JSON object")
        if type(record.get("schema_version")) is not int or record["schema_version"] != schema_version or type(record.get("sample_rate_hz")) not in (int, float) or record["sample_rate_hz"] != sample_rate_hz:
            raise ValueError(f"Line {line_number}: schema version/sample rate mismatch")
        if not isinstance(record.get("run_id"), str) or not record["run_id"].strip():
            raise ValueError(f"Line {line_number}: nonempty anonymous run_id required")
        if record.get("feature_names") != feature_names:
            raise ValueError(f"Line {line_number}: feature names/order mismatch")
        raw_features = record.get("features")
        if not isinstance(raw_features, list) or not raw_features or any(
            not isinstance(frame, list) or len(frame) != len(feature_names)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in frame)
            for frame in raw_features
        ):
            raise ValueError(f"Line {line_number}: expected finite numeric T x F features")
        features = torch.tensor(raw_features, dtype=torch.float32)
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != len(feature_names):
            raise ValueError(f"Line {line_number}: expected nonempty T x F features")
        if not torch.isfinite(features).all():
            raise ValueError(f"Line {line_number}: features must be finite")
        sample = dict(record, features=features)
        if labeled:
            if record.get("label_names") != label_names:
                raise ValueError(f"Line {line_number}: label names/order mismatch")
            raw_labels = record.get("labels")
            if not isinstance(raw_labels, list) or len(raw_labels) != len(label_names) or any(type(value) not in (int, float) or value not in (0, 1) for value in raw_labels):
                raise ValueError(f"Line {line_number}: labels must be a complete binary vector")
            labels = torch.tensor(raw_labels, dtype=torch.float32)
            if labels.shape != (len(label_names),) or not ((labels == 0) | (labels == 1)).all():
                raise ValueError(f"Line {line_number}: labels must be a binary vector")
            unjudged_labels = record.get("unjudged_labels", [])
            if not isinstance(unjudged_labels, list) or any(name not in label_names for name in unjudged_labels) \
                    or len(set(unjudged_labels)) != len(unjudged_labels):
                raise ValueError(f"Line {line_number}: unjudged_labels must list unique label names")
            if any(raw_labels[label_names.index(name)] != 0 for name in unjudged_labels):
                raise ValueError(f"Line {line_number}: an unjudged label must be written as 0")
            sample["record_label_mask"] = torch.tensor([0.0 if name in unjudged_labels else 1.0 for name in label_names])
            split = record.get("split")
            if split not in ("train", "val", "test"):
                raise ValueError(f"Line {line_number}: split must be train/val/test")
            if run_splits.setdefault(record["run_id"], split) != split:
                raise ValueError(f"Line {line_number}: run_id crosses splits")
            driver_id = record.get("driver_id")
            if driver_id is not None:
                if not isinstance(driver_id, str) or not driver_id.strip():
                    raise ValueError(f"Line {line_number}: driver_id must be anonymous nonempty string")
                if driver_splits.setdefault(driver_id, split) != split:
                    raise ValueError(f"Line {line_number}: driver_id crosses splits")
            sample["labels"] = labels
        records.append(sample)
    if not records:
        raise ValueError("No records found")
    return records


def fit_normalization(records):
    frames = torch.cat([record["features"] for record in records])
    mean = frames.mean(0)
    standard_deviation = frames.std(0, unbiased=False)
    scale = torch.where(standard_deviation < MIN_FEATURE_STD, torch.ones_like(standard_deviation), standard_deviation)
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
        raise ValueError("Nonfinite normalization statistics; check feature magnitudes")
    return mean, scale


def make_batch(records, mean, scale, augmentation=None, generator=None, augmentation_stats=None):
    sequences = []
    for record in records:
        features = record["features"]
        if augmentation is not None:
            features = augment_features(features, record["feature_names"], augmentation, generator, augmentation_stats)
        sequences.append((features - mean) / scale)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    return pad_sequence(sequences, batch_first=True), lengths


def make_train_batch(train_records, entries, mean, scale, augmentation, generator, augmentation_stats):
    """Builds one normalized, padded train batch for the shuffled entries, augmenting it as configured."""
    augmented_copies = augmentation.get("augmented_copies") if augmentation is not None else None
    if augmented_copies:
        batch = make_copy_batch(train_records, entries, augmentation, generator, augmentation_stats)
        features, lengths = make_batch(batch, mean, scale)
    else:
        batch = [train_records[index] for index in entries]
        features, lengths = make_batch(batch, mean, scale, augmentation, generator, augmentation_stats)
    labels = torch.stack([record["labels"] for record in batch])
    label_masks = torch.stack([record["label_mask"] for record in batch])
    return features, lengths, labels, label_masks


def iterate_prefetched(make_item, arguments, prefetch_count):
    """Yields make_item(argument) in order while up to prefetch_count later items are built on one background thread.

    A single worker runs the calls one at a time in submission order, so random generators they share are consumed in
    the same order as a plain loop and results stay identical. A worker error is raised when its item is requested.
    """
    argument_iterator = iter(arguments)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="train-batch") as executor:
        pending = deque(executor.submit(make_item, argument) for argument in itertools.islice(argument_iterator, prefetch_count))
        try:
            while pending:
                item = pending.popleft().result()
                for argument in itertools.islice(argument_iterator, 1):
                    pending.append(executor.submit(make_item, argument))
                yield item
        finally:
            for future in pending:
                future.cancel()


def log_batch_progress(epoch, epoch_count, batch, batch_count, epoch_loss_sum, recent_loss_sum, recent_batch_count):
    """Logs the running train BCE inside an epoch: the epoch average so far and the average of the latest batches."""
    LOGGER.info("  batch %d/%d (epoch %d/%d)  train_bce %.4f  last %d batches %.4f", batch, batch_count, epoch, epoch_count,
                epoch_loss_sum / batch, recent_batch_count, recent_loss_sum / recent_batch_count)


def log_epoch_progress(epoch, epoch_count, train_bce, val_bce, is_best_epoch, elapsed_seconds):
    """Logs one finished epoch with the remaining time estimated from the average epoch duration so far."""
    remaining_seconds = elapsed_seconds / epoch * (epoch_count - epoch)
    LOGGER.info("epoch %d/%d  train_bce %.4f  val_bce %.4f%s  elapsed %s  eta %s", epoch, epoch_count, train_bce,
                val_bce, "  *best" if is_best_epoch else "", format_duration(elapsed_seconds),
                format_duration(remaining_seconds))


def format_duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m{seconds:02d}s"


def make_copy_batch(records, entries, augmentation, generator, augmentation_stats):
    """Turns shuffled epoch entries into train sections when augmented_copies is set.

    Entry e is copy e // len(records) of section e % len(records): copy 0 is the original, and every other copy is a
    new augmented draw, so each epoch sees the original plus augmented_copies fresh variants of every section.
    """
    batch = []
    for entry in entries:
        record = records[entry % len(records)]
        is_original = entry < len(records)
        if is_original:
            batch.append(record)
            continue

        augmented_features = augment_features(record["features"], record["feature_names"], augmentation, generator,
                                              augmentation_stats)
        batch.append(dict(record, features=augmented_features))
    return batch


def validate_device_name(name):
    if not isinstance(name, str):
        raise ValueError("Device must be auto, cpu, cuda or cuda:<index>")
    if name in ("auto", "cpu", "cuda"):
        return name
    if name.startswith("cuda:") and name[5:].isascii() and name[5:].isdigit():
        return name
    raise ValueError("Device must be auto, cpu, cuda or cuda:<index>")


def resolve_device(name="auto"):
    validate_device_name(name)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; install a CUDA-enabled PyTorch build and check the NVIDIA driver")
    index = 0 if name == "cuda" else int(name[5:])
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} unavailable; found {torch.cuda.device_count()} device(s)")
    # Configure cuBLAS before the model creates CUDA tensors/handles.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return torch.device("cuda", index)


@contextmanager
def training_runtime(seed, deterministic):
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    previous_cudnn_deterministic = torch.backends.cudnn.deterministic
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
        torch.backends.cudnn.benchmark = previous_benchmark
        torch.backends.cudnn.deterministic = previous_cudnn_deterministic


def summarize_predictions(losses, predicted, actual, judged):
    """BCE, micro F1 and per-label counts over the judged (label_mask) entries only; bce is None when none is judged."""
    true_positive = predicted & actual & judged
    false_positive = predicted & ~actual & judged
    false_negative = ~predicted & actual & judged
    judged_count = judged.sum().item()
    denominator = 2 * true_positive.sum().item() + false_positive.sum().item() + false_negative.sum().item()
    per_label = []
    for count, judged_label_count, tp, fp, fn in zip((actual & judged).sum(0).tolist(), judged.sum(0).tolist(),
                                                      true_positive.sum(0).tolist(), false_positive.sum(0).tolist(),
                                                      false_negative.sum(0).tolist()):
        per_label.append({"positive_count": count, "judged_count": judged_label_count,
                          "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                          "true_positive": tp, "false_positive": fp, "false_negative": fn})
    return {"bce": (losses * judged).sum().item() / judged_count if judged_count else None,
            "micro_f1": 2 * true_positive.sum().item() / denominator if denominator else 0.0,
            "samples": len(losses),
            "per_label": per_label}


def evaluate(model, records, mean, scale, batch_size, section_features=None, thresholds=None):
    """Metrics over the labels judged in each record; per_section repeats them for each section feature kind.

    section_features maps a section feature name to its index; a section with several active kinds counts in each.
    thresholds is a per-label probability list for F1; None flags at probability 0.5.
    """
    metrics, _ = evaluate_with_probabilities(model, records, mean, scale, batch_size, section_features, thresholds)
    return metrics


def evaluate_with_probabilities(model, records, mean, scale, batch_size, section_features=None, thresholds=None):
    """evaluate() that also returns the N x labels probability tensor of the records."""
    model.eval()
    device = next(model.parameters()).device
    loss_batches, probability_batches = [], []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            features, lengths = make_batch(batch, mean, scale)
            labels = torch.stack([record["labels"] for record in batch]).to(device)
            logits = model(features.to(device), lengths)
            loss_batches.append(nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none").cpu())
            probability_batches.append(torch.sigmoid(logits).cpu())
    losses = torch.cat(loss_batches)
    probabilities = torch.cat(probability_batches)
    if thresholds is None:
        thresholds = [DEFAULT_LABEL_THRESHOLD] * probabilities.shape[1]
    predicted = probabilities >= torch.tensor(thresholds, dtype=probabilities.dtype)
    actual = torch.stack([record["labels"] for record in records]).bool()
    judged = torch.stack([record["label_mask"] for record in records]).bool()
    metrics = summarize_predictions(losses, predicted, actual, judged)
    if section_features:
        metrics["per_section"] = {}
        for name, feature_index in section_features.items():
            in_section = torch.tensor([is_section_active(record, feature_index) for record in records])
            if in_section.any():
                metrics["per_section"][name] = summarize_predictions(losses[in_section], predicted[in_section],
                                                                     actual[in_section], judged[in_section])
    return metrics, probabilities


def to_dtype_value(value, dtype):
    """value rounded to dtype, as a Python float that compares with a tensor of dtype without further rounding."""
    return torch.tensor(value, dtype=dtype).item()


def flagged_f1(label_probabilities, label_actual, threshold):
    """F1 of flagging the sections at or above threshold; the caller guarantees at least one positive."""
    flagged = label_probabilities >= threshold
    true_positive = (flagged & label_actual).sum().item()
    false_positive = (flagged & ~label_actual).sum().item()
    false_negative = (~flagged & label_actual).sum().item()
    return 2 * true_positive / (2 * true_positive + false_positive + false_negative)


def select_label_thresholds(probabilities, actual, judged):
    """Per label, the probability threshold with the best F1 on the given (val) sections.

    The cut is placed halfway between the lowest flagged probability and the next lower one, so it does not sit on a
    val sample, and is kept within [MIN_TUNED_LABEL_THRESHOLD, MAX_TUNED_LABEL_THRESHOLD]; a flagged set that no cut in
    that range produces is not a candidate. A label keeps DEFAULT_LABEL_THRESHOLD without a judged negative, with fewer
    than MIN_TUNED_POSITIVE_COUNT judged positives, or when no candidate beats the default's F1. Ties among candidates
    keep the higher threshold, which flags fewer sections.
    """
    thresholds = []
    for label_index in range(probabilities.shape[1]):
        is_judged = judged[:, label_index]
        label_probabilities = probabilities[is_judged, label_index]
        label_actual = actual[is_judged, label_index]
        positive_count = label_actual.sum().item()
        if label_actual.all() or positive_count < MIN_TUNED_POSITIVE_COUNT:
            thresholds.append(DEFAULT_LABEL_THRESHOLD)
            continue

        # Comparisons run in the probabilities' dtype, so the range and every cut are rounded to it: float32(0.9) is
        # below the Python 0.9, and the midpoint of adjacent float32 values can round onto the lower one.
        min_cut = to_dtype_value(MIN_TUNED_LABEL_THRESHOLD, label_probabilities.dtype)
        max_cut = to_dtype_value(MAX_TUNED_LABEL_THRESHOLD, label_probabilities.dtype)
        candidates = sorted(set(label_probabilities.tolist()), reverse=True)
        best_f1, best_threshold = -1.0, None
        for index, candidate in enumerate(candidates):
            next_lower = candidates[index + 1] if index + 1 < len(candidates) else None
            # Flagging down to candidate needs a cut in (next_lower, candidate], which must overlap the allowed range.
            is_reachable = candidate >= min_cut and (next_lower is None or next_lower < max_cut)
            if not is_reachable:
                continue

            cut = candidate if next_lower is None else (candidate + next_lower) / 2
            cut = min(max(to_dtype_value(cut, label_probabilities.dtype), min_cut), max_cut)
            # Only an unclamped midpoint can round onto next_lower; the candidate (exact, within range) cuts there then.
            if next_lower is not None and cut <= next_lower:
                cut = candidate
            f1 = flagged_f1(label_probabilities, label_actual, cut)
            if f1 > best_f1:
                best_f1, best_threshold = f1, cut

        is_better_than_default = (best_threshold is not None
                                  and best_f1 > flagged_f1(label_probabilities, label_actual, DEFAULT_LABEL_THRESHOLD))
        thresholds.append(best_threshold if is_better_than_default else DEFAULT_LABEL_THRESHOLD)
    return thresholds


class LSTMBaseline:
    """Owns training, normalization, checkpoint loading and inference on one device."""

    def __init__(self, device="auto"):
        self._device = resolve_device(device)
        self._model = None
        self._checkpoint = None

    @property
    def device(self):
        return self._device

    @property
    def model(self):
        return self._model

    @property
    def schema(self):
        """Feature/label names and sample rate of the loaded checkpoint, or None before fit/load."""
        return copy.deepcopy(self._checkpoint["schema"]) if self._checkpoint is not None else None

    @property
    def label_thresholds(self):
        """Label -> flag threshold chosen on val; checkpoints from before threshold tuning use 0.5 for every label."""
        if self._checkpoint is None:
            return None
        saved_thresholds = self._checkpoint.get("label_thresholds")
        if saved_thresholds is not None:
            return dict(saved_thresholds)
        return dict.fromkeys(self._checkpoint["schema"]["label_names"], DEFAULT_LABEL_THRESHOLD)

    def fit(self, args):
        """Train a fresh model with resolved settings on the constructor's device and save its best weights."""
        for key in ("epochs", "batch_size", "hidden_size", "num_layers"):
            value = getattr(args, key, 1) if key == "num_layers" else getattr(args, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(args.learning_rate) not in (int, float) or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        validate_regularization(getattr(args, "dropout", 0.0), getattr(args, "weight_decay", 0.0), getattr(args, "pooling", "last"))
        log_every_batches = getattr(args, "log_every_batches", DEFAULT_LOG_EVERY_BATCHES)
        if type(log_every_batches) is not int or log_every_batches < 0:
            raise ValueError("log_every_batches must be a nonnegative integer")
        deterministic = getattr(args, "deterministic", True)
        if type(deterministic) is not bool:
            raise ValueError("deterministic must be true or false")
        with training_runtime(args.seed, deterministic):
            return self._fit(args)

    def _fit(self, args):
        num_layers = getattr(args, "num_layers", 1)
        dropout = getattr(args, "dropout", 0.0)
        weight_decay = getattr(args, "weight_decay", 0.0)
        pooling = getattr(args, "pooling", "last")
        log_every_batches = getattr(args, "log_every_batches", DEFAULT_LOG_EVERY_BATCHES)
        schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
        sample_rate = schema.get("sample_rate_hz")
        if type(schema.get("schema_version")) is not int or schema["schema_version"] not in SUPPORTED_SCHEMA_VERSIONS or isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)) or not math.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError(f"Schema requires a version in {SUPPORTED_SCHEMA_VERSIONS} and finite positive sample_rate_hz")
        for key in ("feature_names", "label_names"):
            names = schema[key]
            if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
                raise ValueError(f"{key} must contain unique nonempty names")
        section_features = section_feature_indices(schema)
        augmentation = validate_augmentation(getattr(args, "augmentation", None), schema)
        augmentation_seed = getattr(args, "augmentation_seed", None)
        if augmentation_seed is None:
            augmentation_seed = (args.seed + AUGMENTATION_SEED_OFFSET) % (1 << 63)
        augmentation_generator = torch.Generator().manual_seed(augmentation_seed)
        augmentation_stats = {name: {key: 0 for key in AUGMENTATION_STAT_KEYS}
                              for name in augmentation["features"]} if augmentation is not None else {}
        data_bytes = Path(args.data).read_bytes()
        data_sha256 = hashlib.sha256(data_bytes).hexdigest()
        records = load_records(args.data, schema["feature_names"], schema["label_names"], sample_rate_hz=sample_rate,
                               data_bytes=data_bytes, schema_version=schema["schema_version"])
        attach_label_masks(records, schema)
        splits ={split: [record for record in records if record["split"] == split] for split in ("train", "val", "test")}
        if not splits["train"] or not splits["val"]:
            raise ValueError("Nonempty train and val splits required")
        for split in ("train", "val"):
            if not any(record["label_mask"].any() for record in splits[split]):
                raise ValueError(f"No label is judged in any {split} section; check label_sections and the section features")
        if not splits["test"]:
            warnings.warn("No held-out test split; validation metrics were used for model selection")
        if augmentation is not None:
            for record in splits["train"]:
                validate_augmentation_bounds(record["features"], schema["feature_names"], augmentation)
        mean, scale = fit_normalization(splits["train"])
        # Prevalence among the train sections that judge the label, so unjudged sections do not dilute it.
        train_labels = torch.stack([record["labels"] for record in splits["train"]])
        train_masks = torch.stack([record["label_mask"] for record in splits["train"]])
        judged_counts = train_masks.sum(0)
        prevalence = (train_labels * train_masks).sum(0) / judged_counts.clamp(min=1)
        for name, rate, judged_count in zip(schema["label_names"], prevalence.tolist(), judged_counts.tolist()):
            if judged_count == 0:
                warnings.warn(f"Training label {name!r} is not judged in any train section; it cannot be learned")
            elif rate in (0.0, 1.0):
                warnings.warn(f"Training label {name!r} has only one class; discrimination cannot be learned")
        model = SectionLSTM(len(schema["feature_names"]), len(schema["label_names"]), args.hidden_size, num_layers=num_layers,
                            dropout=dropout, pooling=pooling).to(self.device)
        # Plain Adam without decay keeps earlier results reproducible; decay is decoupled (AdamW) when requested.
        if weight_decay > 0:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best_loss = math.inf
        best_state = None
        best_epoch = None
        epoch_history = []
        augmented_copies = augmentation.get("augmented_copies") if augmentation is not None else None
        samples_per_section = 1 + augmented_copies if augmented_copies else 1
        samples_per_epoch = len(splits["train"]) * samples_per_section
        batches_per_epoch = math.ceil(samples_per_epoch / args.batch_size)
        LOGGER.info("Training on %s: %d train sections x %d = %d samples, %d batches/epoch, %d epochs, %d val sections",
                    self.device, len(splits["train"]), samples_per_section, samples_per_epoch,
                    batches_per_epoch, args.epochs, len(splits["val"]))
        training_start = time.perf_counter()
        for epoch in range(args.epochs):
            model.train()
            epoch_loss_sum = 0.0
            epoch_batch_count = 0
            recent_loss_sum = 0.0
            recent_batch_count = 0
            order = torch.randperm(samples_per_epoch).tolist()
            epoch_entries = [order[start:start + args.batch_size] for start in range(0, len(order), args.batch_size)]
            # CPU augmentation of the next batches overlaps the device work on the current one.
            train_batches = iterate_prefetched(
                lambda entries: make_train_batch(splits["train"], entries, mean, scale, augmentation,
                                                 augmentation_generator, augmentation_stats),
                epoch_entries, TRAIN_BATCH_PREFETCH_COUNT)
            with closing(train_batches):
                for features, lengths, labels, label_masks in train_batches:
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    label_masks = label_masks.to(self.device)
                    optimizer.zero_grad()
                    # Mean over the judged labels; with every label judged this equals the plain mean BCE.
                    losses = nn.functional.binary_cross_entropy_with_logits(model(features, lengths), labels, reduction="none")
                    loss = (losses * label_masks).sum() / label_masks.sum().clamp(min=1)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss; check feature magnitudes")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss_sum += loss.item()
                    epoch_batch_count += 1
                    recent_loss_sum += loss.item()
                    recent_batch_count += 1
                    # The epoch line below already covers the last batch, so it is not logged twice.
                    if log_every_batches and epoch_batch_count % log_every_batches == 0 and epoch_batch_count < batches_per_epoch:
                        log_batch_progress(epoch + 1, args.epochs, epoch_batch_count, batches_per_epoch,
                                           epoch_loss_sum, recent_loss_sum, recent_batch_count)
                        recent_loss_sum = 0.0
                        recent_batch_count = 0
            metrics = evaluate(model, splits["val"], mean, scale, args.batch_size)
            if metrics["bce"] is None or not math.isfinite(metrics["bce"]):
                raise ValueError("Nonfinite validation loss")
            is_best_epoch = metrics["bce"] < best_loss
            if is_best_epoch:
                best_loss, best_state, best_epoch = metrics["bce"], {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, epoch + 1
            train_bce = epoch_loss_sum / epoch_batch_count
            # Counts at probability 0.5; per-label thresholds are only chosen after training.
            epoch_history.append({"epoch": epoch + 1, "train_bce": train_bce, "val_bce": metrics["bce"],
                                  "val_label_counts": [{key: label[key] for key in ("true_positive", "false_positive", "false_negative")}
                                                       for label in metrics["per_label"]]})
            log_epoch_progress(epoch + 1, args.epochs, train_bce, metrics["bce"], is_best_epoch,
                               time.perf_counter() - training_start)
        model.load_state_dict(best_state)
        metrics = {split: evaluate(model, samples, mean, scale, args.batch_size, section_features) for split, samples in splits.items() if samples}
        # Thresholds are chosen on val only; test metrics at these thresholds are the held-out estimate.
        _, val_probabilities = evaluate_with_probabilities(model, splits["val"], mean, scale, args.batch_size)
        label_thresholds = select_label_thresholds(val_probabilities,
                                                   torch.stack([record["labels"] for record in splits["val"]]).bool(),
                                                   torch.stack([record["label_mask"] for record in splits["val"]]).bool())
        tuned_metrics = {split: evaluate(model, samples, mean, scale, args.batch_size, section_features, label_thresholds)
                         for split, samples in splits.items() if samples}
        label_threshold_map = dict(zip(schema["label_names"], label_thresholds))
        LOGGER.info("Label thresholds chosen on val: %s",
                    ", ".join(f"{name} {threshold:.3f}" for name, threshold in label_threshold_map.items()))
        constant_model = SectionLSTM(len(schema["feature_names"]), len(schema["label_names"]), args.hidden_size, num_layers=num_layers,
                                     pooling=pooling).to(self.device)
        with torch.no_grad():
            constant_model.classifier.weight.zero_()
            constant_model.classifier.bias.copy_(torch.logit(prevalence.clamp(1e-6, 1 - 1e-6)).to(self.device))
        reference_metrics = {split: evaluate(constant_model, samples, mean, scale, args.batch_size, section_features) for split, samples in splits.items() if samples}
        for name, counts in augmentation_stats.items():
            if counts["attempted"] and counts["applied"] / counts["attempted"] < MIN_AUGMENTATION_APPLY_RATE:
                warnings.warn(f"Augmentation {name!r} applied to less than 10% of attempts; inspect bounds/thresholds and strength")
        checkpoint = {"format_version": 1, "schema": schema, "hidden_size": args.hidden_size, "num_layers": num_layers,
                      "dropout": dropout, "pooling": pooling,
                      "mean": mean, "scale": scale, "state_dict": best_state,
                      "seed": args.seed, "best_epoch": best_epoch, "metrics": metrics,
                      "label_thresholds": label_threshold_map, "tuned_metrics": tuned_metrics,
                      "prevalence_baseline": reference_metrics,
                      "augmentation": augmentation,
                      "augmentation_seed": augmentation_seed, "augmentation_stats": augmentation_stats,
                      "training_args": {key: value for key, value in vars(args).items() if key not in ("data", "schema", "output", "config")},
                      "device": str(self.device), "cuda_version": torch.version.cuda,
                      "torch_version": str(torch.__version__),
                      "python_version": sys.version, "data_sha256": data_sha256}
        checkpoint["training_args"]["device"] = str(self.device)
        checkpoint["training_args"]["num_layers"] = num_layers
        checkpoint["training_args"]["dropout"] = dropout
        checkpoint["training_args"]["weight_decay"] = weight_decay
        checkpoint["training_args"]["pooling"] = pooling
        checkpoint["training_args"]["deterministic"] = getattr(args, "deterministic", True)
        self._model = model
        self._checkpoint = checkpoint
        self.save(args.output)
        return {"lstm": metrics, "lstm_tuned_thresholds": tuned_metrics, "label_thresholds": label_threshold_map,
                "prevalence_baseline": reference_metrics, "label_names": schema["label_names"],
                "best_epoch": best_epoch, "epoch_history": epoch_history,
                "augmentation_stats": augmentation_stats, "device": str(self.device)}

    def save(self, path):
        self._require_model()
        checkpoint = dict(self._checkpoint)
        checkpoint["state_dict"] = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        checkpoint["mean"] = checkpoint["mean"].cpu()
        checkpoint["scale"] = checkpoint["scale"].cpu()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path, device="auto"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format_version"] != 1:
            raise ValueError("Unsupported checkpoint format")
        baseline = cls(device)
        schema = checkpoint["schema"]
        baseline._model = SectionLSTM(len(schema["feature_names"]), len(schema["label_names"]), checkpoint["hidden_size"],
                                     num_layers=checkpoint.get("num_layers", 1), dropout=checkpoint.get("dropout", 0.0),
                                     pooling=checkpoint.get("pooling", "last")).to(baseline.device)
        baseline.model.load_state_dict(checkpoint["state_dict"])
        baseline.model.eval()
        baseline._checkpoint = checkpoint
        return baseline

    def evaluate(self, data_path, batch_size=32):
        self._require_model()
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        schema = self._checkpoint["schema"]
        records = load_records(data_path, schema["feature_names"], schema["label_names"], sample_rate_hz=schema["sample_rate_hz"],
                               schema_version=schema["schema_version"])
        attach_label_masks(records, schema)
        return evaluate(self.model, records, self._checkpoint["mean"], self._checkpoint["scale"], batch_size,
                        section_feature_indices(schema))

    def predict(self, data_path):
        self._require_model()
        schema = self._checkpoint["schema"]
        records = load_records(data_path, schema["feature_names"], schema["label_names"], labeled=False, sample_rate_hz=schema["sample_rate_hz"],
                               schema_version=schema["schema_version"])
        attach_label_masks(records, schema)
        predictions = []
        self.model.eval()
        with torch.no_grad():
            for record in records:
                features, lengths = make_batch([record], self._checkpoint["mean"], self._checkpoint["scale"])
                probabilities = self.model(features.to(self.device), lengths).sigmoid()[0].cpu().tolist()
                # Labels the scorer never judges in this section were not trained there, so they are not reported.
                judged_probabilities = {name: probability for name, probability, is_judged
                                        in zip(schema["label_names"], probabilities, record["label_mask"].tolist()) if is_judged}
                prediction = {"run_id": record["run_id"], "section_id": record.get("section_id"),
                              "schema_version": schema["schema_version"], "model_format_version": self._checkpoint["format_version"],
                              "probabilities": judged_probabilities}
                # A v2 task record names its task and the route points it spans instead of one section_id.
                prediction.update({key: record[key] for key in ("task", "points") if key in record})
                predictions.append(prediction)
        return predictions

    def _require_model(self):
        if self.model is None or self._checkpoint is None:
            raise ValueError("Fit or load a model before evaluation, prediction or saving")


def train(args):
    baseline = LSTMBaseline(getattr(args, "device", "auto"))
    result = baseline.fit(args)
    print(json.dumps(result))
    return baseline


def predict(args):
    baseline = LSTMBaseline.load(args.checkpoint, device=getattr(args, "device", "auto"))
    for result in baseline.predict(args.data):
        print(json.dumps(result))


def export_augmented_dataset(args):
    """Writes the dataset with every train section followed by augmented_copies fixed, seeded augmented copies.

    Val/test records are written unchanged, so the output trains as-is (without an augmentation setting, or the copies
    are augmented again). Each train record gets augmentation_copy (0 is the original). Only changed values of the
    augmented continuous features are rewritten; every other value keeps its source text. A metadata file next to the
    output records the source hash, settings, seed and counts.
    """
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    augmentation = validate_augmentation(args.augmentation, schema)
    if augmentation is None or "augmented_copies" not in augmentation:
        raise ValueError("augment requires augmentation settings with augmented_copies")

    augmented_copies = augmentation["augmented_copies"]
    augmentation_seed = args.augmentation_seed
    if augmentation_seed is None:
        augmentation_seed = (args.seed + AUGMENTATION_SEED_OFFSET) % (1 << 63)
    generator = torch.Generator().manual_seed(augmentation_seed)
    stats = {name: {key: 0 for key in AUGMENTATION_STAT_KEYS}
             for name in augmentation["features"]}

    data_bytes = Path(args.data).read_bytes()
    records = load_records(args.data, schema["feature_names"], schema["label_names"],
                           sample_rate_hz=schema["sample_rate_hz"], data_bytes=data_bytes,
                           schema_version=schema["schema_version"])
    raw_records = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    written_by_split = {}
    with open(output, "w", encoding="utf-8") as output_file:
        for record, raw_record in zip(records, raw_records):
            split = record["split"]
            if split != "train":
                output_file.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
                written_by_split[split] = written_by_split.get(split, 0) + 1
                continue

            output_file.write(json.dumps(dict(raw_record, augmentation_copy=0), ensure_ascii=False) + "\n")
            for copy_index in range(1, augmented_copies + 1):
                augmented = augment_features(record["features"], record["feature_names"], augmentation, generator, stats)
                frames = [list(frame) for frame in raw_record["features"]]
                for timestep, feature_index in (augmented != record["features"]).nonzero().tolist():
                    frames[timestep][feature_index] = augmented[timestep, feature_index].item()
                augmented_record = dict(raw_record, features=frames, augmentation_copy=copy_index)
                output_file.write(json.dumps(augmented_record, ensure_ascii=False) + "\n")
            written_by_split[split] = written_by_split.get(split, 0) + 1 + augmented_copies

    summary = {"output": str(output), "source_data": str(Path(args.data).resolve()),
               "source_sha256": hashlib.sha256(data_bytes).hexdigest(), "schema": str(Path(args.schema).resolve()),
               "augmentation": augmentation, "augmentation_seed": augmentation_seed,
               "records_by_split": written_by_split, "augmentation_stats": stats}
    output.with_suffix(".meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return number


def validate_regularization(dropout=0.0, weight_decay=0.0, pooling="last"):
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if type(weight_decay) not in (int, float) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if pooling not in POOLING_MODES:
        raise ValueError(f"pooling must be one of {', '.join(POOLING_MODES)}")


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Must be finite and positive")
    return number


def add_training_arguments(command_parser):
    command_parser.add_argument("--config", help="JSON training settings; explicit CLI values override these")
    command_parser.add_argument("--data")
    command_parser.add_argument("--schema")
    command_parser.add_argument("--output")
    command_parser.add_argument("--augmentation", help="JSON augmentation settings; overrides config augmentation")
    command_parser.add_argument("--epochs", type=positive_int)
    command_parser.add_argument("--batch-size", type=positive_int)
    command_parser.add_argument("--hidden-size", type=positive_int)
    command_parser.add_argument("--num-layers", type=positive_int, help="Number of stacked LSTM layers (default: 1)")
    command_parser.add_argument("--learning-rate", type=positive_float)
    command_parser.add_argument("--dropout", type=float, help="Dropout on the readout and between stacked layers, in [0, 1) (default: 0)")
    command_parser.add_argument("--weight-decay", type=float, help="Decoupled AdamW weight decay; 0 uses Adam (default: 0)")
    command_parser.add_argument("--pooling", choices=POOLING_MODES, help="Sequence readout: last hidden state or mean+max over time (default: last)")
    command_parser.add_argument("--seed", type=int)
    command_parser.add_argument("--log-every-batches", type=int,
                                help=f"Log the running train BCE every N batches; 0 logs only per epoch (default: {DEFAULT_LOG_EVERY_BATCHES})")
    command_parser.add_argument("--augmentation-seed", type=int, help="Independent augmentation RNG seed")
    command_parser.add_argument("--device", help="auto, cpu, cuda or cuda:<index>")
    command_parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_training_arguments(commands.add_parser("train"))
    # Same settings as train, so one config file drives both; --output is the augmented JSONL here.
    add_training_arguments(commands.add_parser("augment", help="Write train sections plus augmented copies to JSONL"))
    inference = commands.add_parser("predict")
    inference.add_argument("--data", required=True)
    inference.add_argument("--checkpoint", required=True)
    inference.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    args = parser.parse_args(argv)
    if args.command == "predict":
        try:
            validate_device_name(args.device)
        except ValueError as error:
            parser.error(str(error))
        return args
    # The config output is the checkpoint path, so the augmented JSONL path must be given explicitly.
    if args.command == "augment" and args.output is None:
        parser.error("augment requires --output, the augmented JSONL path")
    defaults = {"epochs": 20, "batch_size": 32, "hidden_size": 64, "num_layers": 1, "learning_rate": 0.001, "seed": 42,
                "dropout": 0.0, "weight_decay": 0.0, "pooling": "last", "log_every_batches": DEFAULT_LOG_EVERY_BATCHES,
                "data": None, "schema": None, "output": None, "augmentation": None, "augmentation_seed": None,
                "device": "auto", "deterministic": True}
    configured = {}
    try:
        if args.config:
            config_path = Path(args.config)
            configured = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(configured, dict) or set(configured) - set(defaults):
                raise ValueError("Unknown training configuration keys")
            for key in ("data", "schema", "output"):
                if key in configured:
                    if not isinstance(configured[key], str) or not configured[key].strip():
                        raise ValueError(f"{key} must be a nonempty path")
                    configured[key] = str((config_path.parent / configured[key]).resolve())
        for key, default in defaults.items():
            cli_value = getattr(args, key)
            value = cli_value if cli_value is not None else configured.get(key, default)
            if key in ("epochs", "batch_size", "hidden_size", "num_layers", "seed"):
                if type(value) is not int or (key != "seed" and value <= 0):
                    raise ValueError(f"{key} must be {'an integer' if key == 'seed' else 'a positive integer'}")
            if key == "learning_rate" and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                raise ValueError("learning_rate must be finite and positive")
            if key == "log_every_batches" and (type(value) is not int or value < 0):
                raise ValueError("log_every_batches must be a nonnegative integer")
            if key in ("dropout", "weight_decay", "pooling"):
                validate_regularization(**{key: value})
            if key == "augmentation_seed" and value is not None and type(value) is not int:
                raise ValueError("augmentation_seed must be an integer or null")
            if key == "device":
                validate_device_name(value)
            if key == "deterministic" and type(value) is not bool:
                raise ValueError("deterministic must be true or false")
            if key in ("data", "schema", "output") and not value:
                raise ValueError(f"Supply --{key} or {key} in --config")
            if key == "augmentation" and cli_value is not None:
                value = json.loads(Path(cli_value).read_text(encoding="utf-8"))
            setattr(args, key, value)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return args


def main():
    # Progress goes to stderr so stdout keeps only the final JSON result.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    args = parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "augment":
        print(json.dumps(export_augmented_dataset(args), ensure_ascii=False))
    else:
        predict(args)


if __name__ == "__main__":
    main()
