"""CPU/stdlib contract tests; also discoverable by pytest when available."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rtc_sdd.split import (  # noqa: E402
    STRATA, SplitValidationError, largest_remainder_quotas, prepare_train_val_split,
)


class TrainValSplitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="rtc-sdd-split-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "input"
        (self.root / "meta").mkdir(parents=True)
        self.expected_keys, self.complete_pairs, self.singletons = set(), [], set()
        for split in ("train", "dev"):
            labels, pairs = [], []
            # Identical stratum sizes exercise exact fractional remainder ties.
            for language, label in STRATA:
                for index in range(8 if split == "dev" else 3):
                    anchor = f"offline/{language}/{label}_{index}.wav"
                    online = f"online/{language}/{label}_{index}.wav"
                    labels.extend([f"{anchor} {label}", f"{online} {label}"])
                    pairs.append([f"{split}/{anchor}", f"{split}/{online}"])
                    self.complete_pairs.append(tuple(pairs[-1]))
                singleton = f"offline/{language}/{label}_singleton.wav"
                labels.append(f"{singleton} {label}")
                pairs.append([f"{split}/{singleton}", ""])
                self.singletons.add(f"{split}/{singleton}")
            (self.root / f"{split}_label.txt").write_text("\n".join(labels) + "\n")
            self._write_pairs(split, pairs)
            self.expected_keys.update(f"{split}/{line.split()[0]}" for line in labels)
        self.output = self.base / "split"

    def _write_pairs(self, split, rows):
        with (self.root / "meta" / f"{split}_offline_online_pairs.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["offline_id", "online_id"])
            writer.writerows(rows)

    def _pairs(self, split):
        with (self.root / "meta" / f"{split}_offline_online_pairs.csv").open(newline="") as stream:
            return list(csv.reader(stream))[1:]

    def _rows(self, role):
        return [json.loads(line) for line in (self.output / f"{role}_rows.jsonl").read_text().splitlines()]

    def _snapshot(self):
        return {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.output.iterdir()}

    def test_determinism_and_idempotency(self):
        first = prepare_train_val_split(self.root, self.output)
        before = self._snapshot()
        second = prepare_train_val_split(self.root, self.output)
        self.assertEqual(first, second)
        self.assertEqual(before, self._snapshot())
        other = self.base / "another-output"
        self.assertEqual(first, prepare_train_val_split(self.root, other))
        for name, (payload, _) in before.items():
            self.assertEqual(payload, (other / name).read_bytes())
        # Freeze the ranking rule independently of the implementation.
        expected = set()
        for language, label in STRATA:
            candidates = [offline for offline, _ in self.complete_pairs
                          if offline.startswith(f"dev/offline/{language}/{label}_")]
            ranked = sorted(candidates, key=lambda key: (hashlib.sha256(f"20261027|{key}".encode()).hexdigest(), key))
            expected.update(ranked[:first["selection"]["val_pair_quotas"][f"{language}/{label}"]])
        self.assertEqual(expected, {row["pair_anchor"] for row in self._rows("val")})

    def test_pairs_stay_together_exact_coverage_and_singletons(self):
        manifest = prepare_train_val_split(self.root, self.output)
        train, val = self._rows("train"), self._rows("val")
        train_keys = {row["source_key"] for row in train}
        val_keys = {row["source_key"] for row in val}
        self.assertFalse(train_keys & val_keys)
        self.assertEqual(self.expected_keys, train_keys | val_keys)
        self.assertEqual(len(self.expected_keys), len(train) + len(val))
        self.assertTrue(self.singletons <= train_keys)
        for offline, online in self.complete_pairs:
            self.assertEqual(offline in val_keys, online in val_keys)
        for role in ("train", "val"):
            rows = self._rows(role)
            for row in rows:
                self.assertEqual(role, row["new_role"])
                self.assertEqual(row["source_key"].split("/")[0], row["original_split"])
                self.assertIn(row["pair_anchor"], train_keys if role == "train" else val_keys)
            pairs = [json.loads(line) for line in (self.output / f"{role}_pairs.jsonl").read_text().splitlines()]
            self.assertEqual(manifest["counts"]["new_roles"][role]["complete_pairs"], len(pairs))
        self.assertTrue(all(row["original_split"] == "dev" for row in val))

    def test_exact_real_world_quota_and_tie_break(self):
        counts = dict(zip(STRATA, (479, 2365, 918, 3703)))
        self.assertEqual(dict(zip(STRATA, (96, 473, 184, 740))), largest_remainder_quotas(counts))
        self.assertEqual(dict(zip(STRATA, (2, 2, 1, 1))),
                         largest_remainder_quotas(dict.fromkeys(reversed(STRATA), 8)))
        manifest = prepare_train_val_split(self.root, self.output)
        actual = Counter(f'{row["language"]}/{row["label"]}' for row in self._rows("val"))
        self.assertEqual({key: 2 * value for key, value in manifest["selection"]["val_pair_quotas"].items()}, actual)
        with self.assertRaises(SplitValidationError):
            largest_remainder_quotas(counts, Fraction(1))

    def test_cross_split_reference_rejected(self):
        rows = self._pairs("dev")
        rows[0][1] = rows[0][1].replace("dev/", "train/", 1)
        self._write_pairs("dev", rows)
        with self.assertRaisesRegex(SplitValidationError, "cross-split"):
            prepare_train_val_split(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_label_and_language_mismatch_rejected(self):
        path = self.root / "dev_label.txt"
        original = path.read_text()
        path.write_text(original.replace("online/en/bonafide_0.wav bonafide", "online/en/bonafide_0.wav spoof"))
        with self.assertRaisesRegex(SplitValidationError, "language/label mismatch"):
            prepare_train_val_split(self.root, self.output)
        path.write_text(original)
        rows = self._pairs("dev")
        rows[0][1] = "dev/online/zh/bonafide_0.wav"
        self._write_pairs("dev", rows)
        with self.assertRaisesRegex(SplitValidationError, "language/label mismatch"):
            prepare_train_val_split(self.root, self.output)

    def test_unsafe_and_hidden_keys_rejected(self):
        path = self.root / "dev_label.txt"
        original = path.read_text()
        for bad in ("../offline/en/a.wav", "/offline/en/a.wav", "offline/en/../a.wav",
                    "offline//en/a.wav", "offline/en/a\\b.wav", "progress/offline/en/a.wav"):
            with self.subTest(key=bad):
                path.write_text(original + f"{bad} spoof\n")
                with self.assertRaises(SplitValidationError):
                    prepare_train_val_split(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_missing_offline_and_duplicate_online_pairing_rejected(self):
        original = self._pairs("dev")
        self._write_pairs("dev", original[1:])
        with self.assertRaisesRegex(SplitValidationError, "every offline"):
            prepare_train_val_split(self.root, self.output)
        rows = [row[:] for row in original]
        rows[1][1] = rows[0][1]
        self._write_pairs("dev", rows)
        with self.assertRaisesRegex(SplitValidationError, "duplicate online"):
            prepare_train_val_split(self.root, self.output)
        rows = [row[:] for row in original]
        rows[0][1] = ""
        self._write_pairs("dev", rows)
        with self.assertRaisesRegex(SplitValidationError, "every online"):
            prepare_train_val_split(self.root, self.output)

    def test_existing_different_identity_and_partial_outputs_refused(self):
        prepare_train_val_split(self.root, self.output)
        before = self._snapshot()
        with self.assertRaisesRegex(SplitValidationError, "identity differs"):
            prepare_train_val_split(self.root, self.output, seed=20261028)
        self.assertEqual(before, self._snapshot())
        empty = self.base / "existing-empty"
        empty.mkdir()
        with self.assertRaisesRegex(SplitValidationError, "incomplete"):
            prepare_train_val_split(self.root, empty)
        self.assertEqual([], list(empty.iterdir()))

    def test_output_and_manifest_tampering_refused_without_overwrite(self):
        prepare_train_val_split(self.root, self.output)
        path = self.output / "val_rows.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b"{}\n")
        before = self._snapshot()
        with self.assertRaisesRegex(SplitValidationError, "SHA256 mismatch"):
            prepare_train_val_split(self.root, self.output)
        self.assertEqual(before, self._snapshot())
        path.write_bytes(original)
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["counts"]["input_total_rows"] += 1
        manifest_path.write_text(json.dumps(manifest))
        before = self._snapshot()
        with self.assertRaisesRegex(SplitValidationError, "SHA256 mismatch"):
            prepare_train_val_split(self.root, self.output)
        self.assertEqual(before, self._snapshot())

    def test_input_fingerprints_and_no_audio_access_needed(self):
        # Fixture contains metadata only. Successful preparation cannot require wav/.
        manifest = prepare_train_val_split(self.root, self.output)
        self.assertFalse((self.root / "wav").exists())
        self.assertEqual(4, len(manifest["input_files"]))
        for name, info in manifest["input_files"].items():
            self.assertEqual(hashlib.sha256((self.root / name).read_bytes()).hexdigest(), info["sha256"])
        for name, info in manifest["outputs"].items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), info["sha256"])
        # Even label-file byte changes that preserve rows change the split identity.
        path = self.root / "dev_label.txt"
        path.write_text(path.read_text().replace(".wav ", ".wav  ", 1))
        with self.assertRaisesRegex(SplitValidationError, "identity differs"):
            prepare_train_val_split(self.root, self.output)


if __name__ == "__main__":
    unittest.main()
