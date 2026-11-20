"""Prepare immutable Train/Val manifests using only labeled Train/Dev metadata.

No audio is opened. Pair anchors describe the registered offline/online relation;
they do not establish speaker identity or an earlier common source recording.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path


DEFAULT_DATA_ROOT = Path("data/RTCFake/data")
DEFAULT_OUTPUT_DIR = Path("artifacts/splits/train_val_v1")
DEFAULT_SEED = 20261027
STRATA = tuple((language, label) for language in ("en", "zh")
               for label in ("bonafide", "spoof"))
OUTPUT_NAMES = ("train_rows.jsonl", "val_rows.jsonl", "train_pairs.jsonl", "val_pairs.jsonl")


class SplitValidationError(ValueError):
    """An input or an existing output fails the frozen split contract."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json_bytes(value, *, pretty=False) -> bytes:
    options = {"indent": 2} if pretty else {"separators": (",", ":")}
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, **options) + "\n").encode("utf-8")


def _canonical_key(key: str, split: str, view: str | None = None) -> tuple[str, str]:
    parts = key.split("/")
    if (len(parts) != 4 or parts[0] not in ("train", "dev") or parts[0] != split
            or parts[1] not in ("offline", "online") or parts[2] not in ("en", "zh")
            or any(part in ("", ".", "..") for part in parts)
            or any(char.isspace() or ord(char) < 32 for char in key)
            or "\\" in key or ":" in key or not parts[-1].endswith(".wav")
            or parts[-1] == ".wav" or (view is not None and parts[1] != view)):
        raise SplitValidationError(f"Unsafe, noncanonical or cross-split key: {key!r}")
    return parts[1], parts[2]


def _read_inputs(root: Path):
    records, anchors, all_pairs, fingerprints = {}, {}, [], {}
    for split in ("train", "dev"):
        relative = f"{split}_label.txt"
        payload = (root / relative).read_bytes()
        fingerprints[relative] = {"sha256": _sha256(payload), "bytes": len(payload)}
        split_records = {}
        for number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
            fields = line.split()
            if len(fields) != 2 or fields[1] not in ("bonafide", "spoof"):
                raise SplitValidationError(f"Invalid label row {relative}:{number}")
            relative_key, label = fields
            key = f"{split}/{relative_key}"
            _, language = _canonical_key(key, split)
            if key in split_records:
                raise SplitValidationError(f"Duplicate label key: {key}")
            split_records[key] = {"source_key": key, "original_split": split,
                                  "label": label, "language": language}
        if not split_records:
            raise SplitValidationError(f"Empty labeled split: {split}")

        relative = f"meta/{split}_offline_online_pairs.csv"
        payload = (root / relative).read_bytes()
        fingerprints[relative] = {"sha256": _sha256(payload), "bytes": len(payload)}
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
        if reader.fieldnames != ["offline_id", "online_id"]:
            raise SplitValidationError(f"Unexpected pairing header: {relative}")
        seen_offline, seen_online = set(), set()
        for number, entry in enumerate(reader, 2):
            if set(entry) != {"offline_id", "online_id"} or any(v is None for v in entry.values()):
                raise SplitValidationError(f"Malformed pairing row {relative}:{number}")
            offline, online = entry["offline_id"], entry["online_id"]
            _canonical_key(offline, split, "offline")
            if offline not in split_records or offline in seen_offline:
                raise SplitValidationError(f"Missing label or duplicate offline anchor: {offline}")
            seen_offline.add(offline)
            anchors[offline] = offline
            if not online:
                continue
            _canonical_key(online, split, "online")
            if online not in split_records or online in seen_online:
                raise SplitValidationError(f"Missing label or duplicate online pairing: {online}")
            left, right = split_records[offline], split_records[online]
            if (left["language"], left["label"]) != (right["language"], right["label"]):
                raise SplitValidationError(f"Pair language/label mismatch: {offline}, {online}")
            seen_online.add(online)
            anchors[online] = offline
            all_pairs.append({"offline_id": offline, "online_id": online,
                              "original_split": split, "label": left["label"],
                              "language": left["language"]})
        expected_offline = {key for key in split_records if key.split("/")[1] == "offline"}
        expected_online = set(split_records) - expected_offline
        if seen_offline != expected_offline:
            raise SplitValidationError(f"Pair table does not cover every offline anchor in {split}")
        if seen_online != expected_online:
            raise SplitValidationError(f"Pair table does not uniquely cover every online row in {split}")
        records.update(split_records)
    return records, anchors, all_pairs, fingerprints


def largest_remainder_quotas(counts: dict[tuple[str, str], int], fraction=Fraction(1, 5)):
    """Allocate floor(N*fraction), with exact remainder ties in stratum order."""
    fraction = Fraction(fraction)
    if not 0 < fraction < 1 or any(n < 0 for n in counts.values()):
        raise SplitValidationError("Require 0 < validation fraction < 1 and nonnegative counts")
    ideals = {key: count * fraction for key, count in counts.items()}
    quotas = {key: ideal.numerator // ideal.denominator for key, ideal in ideals.items()}
    total = sum(counts.values()) * fraction
    target = total.numerator // total.denominator
    order = sorted(counts, key=lambda key: (-(ideals[key] - quotas[key]), key))
    for key in order[:target - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def _summary(rows, pairs):
    def count_by(function):
        return dict(sorted(Counter(function(row) for row in rows).items()))
    views = count_by(lambda row: row["source_key"].split("/")[1])
    return {"rows": len(rows), "complete_pairs": len(pairs),
            "offline_only_rows": views.get("offline", 0) - len(pairs),
            "by_view": views,
            "by_label": count_by(lambda row: row["label"]),
            "by_language": count_by(lambda row: row["language"]),
            "by_language_label": count_by(lambda row: f'{row["language"]}/{row["label"]}'),
            "by_original_split": count_by(lambda row: row["original_split"])}


def _verify_existing(output_dir: Path, expected: dict[str, bytes], identity: str):
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise SplitValidationError(f"Refuse to replace existing output: {output_dir}")
    if {child.name for child in output_dir.iterdir()} != set(expected):
        raise SplitValidationError(f"Existing output is incomplete or has unexpected files: {output_dir}")
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise SplitValidationError("Existing manifest must be a regular file")
    try:
        actual_manifest = json.loads(manifest_path.read_bytes())
    except (ValueError, UnicodeError) as error:
        raise SplitValidationError("Existing manifest is invalid") from error
    if not isinstance(actual_manifest, dict) or actual_manifest.get("identity_sha256") != identity:
        raise SplitValidationError("Existing split identity differs; refuse to overwrite")
    for name, payload in expected.items():
        path = output_dir / name
        if path.is_symlink() or not path.is_file() or _sha256(path.read_bytes()) != _sha256(payload):
            raise SplitValidationError(f"Existing output SHA256 mismatch: {name}; refuse to overwrite")


def prepare_train_val_split(data_root=DEFAULT_DATA_ROOT, output_dir=DEFAULT_OUTPUT_DIR,
                            *, seed=DEFAULT_SEED, val_fraction="0.2"):
    """Create the split, or verify identical existing outputs without any writes."""
    root, output_dir = Path(data_root).resolve(), Path(output_dir).absolute()
    try:
        fraction = Fraction(str(val_fraction))
    except (ValueError, ZeroDivisionError) as error:
        raise SplitValidationError("Invalid validation fraction") from error
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SplitValidationError("Seed must be an integer")
    records, anchors, all_pairs, input_files = _read_inputs(root)
    candidates = {stratum: [] for stratum in STRATA}
    for pair in all_pairs:
        if pair["original_split"] == "dev":
            candidates[pair["language"], pair["label"]].append(pair["offline_id"])
    candidate_counts = {key: len(value) for key, value in candidates.items()}
    quotas = largest_remainder_quotas(candidate_counts, fraction)
    if not 0 < sum(quotas.values()) < sum(candidate_counts.values()):
        raise SplitValidationError("Validation must leave at least one complete Dev pair on each side")
    val_anchors = set()
    for key, values in candidates.items():
        ranked = sorted(values, key=lambda offline: (_sha256(f"{seed}|{offline}".encode("utf-8")), offline))
        val_anchors.update(ranked[:quotas[key]])

    rows_by_role, pairs_by_role = {"train": [], "val": []}, {"train": [], "val": []}
    for key in sorted(records):
        role = "val" if anchors[key] in val_anchors else "train"
        rows_by_role[role].append(dict(records[key], new_role=role, pair_anchor=anchors[key]))
    for pair in sorted(all_pairs, key=lambda pair: pair["offline_id"]):
        role = "val" if pair["offline_id"] in val_anchors else "train"
        pairs_by_role[role].append(dict(pair, new_role=role))
    train_keys = {row["source_key"] for row in rows_by_role["train"]}
    val_keys = {row["source_key"] for row in rows_by_role["val"]}
    if train_keys & val_keys or train_keys | val_keys != set(records):
        raise SplitValidationError("Split does not exactly partition input rows")
    for role, pairs in pairs_by_role.items():
        role_keys = train_keys if role == "train" else val_keys
        if any(pair["offline_id"] not in role_keys or pair["online_id"] not in role_keys for pair in pairs):
            raise SplitValidationError("A registered pair was split across Train and Val")
    if len(val_keys) != 2 * len(val_anchors):
        raise SplitValidationError("Val must contain only complete registered Dev pairs")

    payloads = {}
    for role in ("train", "val"):
        for kind, entries in (("rows", rows_by_role[role]), ("pairs", pairs_by_role[role])):
            payloads[f"{role}_{kind}.jsonl"] = b"".join(_json_bytes(row) for row in entries)
    source_hashes = {"rtc_sdd/split.py": _sha256(Path(__file__).read_bytes())}
    manifest = {
        "schema_version": "rtc_sdd.train_val_split.v1", "split_version": "train_val_v1",
        "data_root": str(root), "input_files": input_files, "generator_sources_sha256": source_hashes,
        "selection": {
            "seed": seed, "validation_fraction": {"numerator": fraction.numerator, "denominator": fraction.denominator},
            "eligible": "Original Dev complete registered offline/online pairs only",
            "strata": ["language", "label"],
            "quota_method": "Largest remainder; total=floor(eligible_pairs*fraction); exact rational arithmetic",
            "quota_tie_break": "Ascending lexicographic (language, label)",
            "within_stratum_rank": "Ascending SHA256(UTF-8(str(seed) + '|' + canonical_offline_id)); ties by offline_id",
            "candidate_pairs": {"/".join(key): value for key, value in candidate_counts.items()},
            "val_pair_quotas": {"/".join(key): value for key, value in quotas.items()},
            "val_pairs": len(val_anchors), "model_results_used": False,
        },
        "counts": {
            "input_total_rows": len(records), "input_complete_pairs": len(all_pairs),
            "original_splits": {split: _summary([row for row in records.values() if row["original_split"] == split],
                                                [pair for pair in all_pairs if pair["original_split"] == split])
                                for split in ("train", "dev")},
            "new_roles": {role: _summary(rows_by_role[role], pairs_by_role[role]) for role in ("train", "val")},
            "train_val_row_intersection": len(train_keys & val_keys),
            "covered_input_rows": len(train_keys | val_keys),
        },
        "outputs": {name: {"sha256": _sha256(payload), "bytes": len(payload),
                            "records": len(rows_by_role[name.split("_")[0]]) if "_rows." in name
                            else len(pairs_by_role[name.split("_")[0]])}
                    for name, payload in payloads.items()},
        "scoring_convention": {"label_encoding": {"spoof": 0, "bonafide": 1},
                               "score": "P(spoof)", "threshold": 0.5},
        "validation": ["Train/Dev canonical keys only", "Same split, language and label on both pair ends",
                       "Every offline has exactly one metadata row; every online has exactly one pair",
                       "Input rows covered exactly once; no Train/Val row intersection",
                       "Registered pairs remain intact; all offline-only rows enter Train"],
        "limitations": [
            "Isolation is guaranteed only for registered offline/online pairs.",
            "No speaker identity or earlier common source-recording identity is supplied by these metadata fields; speaker/source-family isolation is unverified.",
            "Original Dev is partly included in new Train and must not be used as an independent full-Dev evaluation set for training with this split.",
            "No Progress/Final metadata or audio was read. No audio was read, copied or modified; no training/evaluation configuration was generated.",
            "Output hashes cover the four JSONL files; the CLI reports manifest.json SHA256 separately to avoid a self-referential checksum.",
        ],
    }
    manifest["identity_sha256"] = _sha256(_json_bytes(manifest, pretty=True))
    payloads["manifest.json"] = _json_bytes(manifest, pretty=True)
    if output_dir.exists() or output_dir.is_symlink():
        _verify_existing(output_dir, payloads, manifest["identity_sha256"])
        return manifest
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_dir.mkdir()
    except FileExistsError:
        _verify_existing(output_dir, payloads, manifest["identity_sha256"])
        return manifest
    # Reserve the destination first, and create every file exclusively. An
    # interrupted directory is intentionally rejected on the next invocation.
    for name, payload in payloads.items():
        with (output_dir / name).open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    return manifest
