"""The launcher's stop before rank 0 reaches the kernel's limit on memory mappings (hpc/mappings.py)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hpc"))

import mappings  # noqa: E402


class Mappings(unittest.TestCase):
    def test_the_share_is_0p9_unless_set(self):
        self.assertEqual(mappings.stop_share({}), 0.9)
        self.assertEqual(mappings.stop_share({"CLIENT_MAPPINGS_STOP": " 0.8 "}), 0.8)
        self.assertEqual(mappings.stop_share({"CLIENT_MAPPINGS_STOP": "0"}), 0.0)       # never stop
        for bad in ("1", "1.5", "-0.1"):
            with self.assertRaises(ValueError):
                mappings.stop_share({"CLIENT_MAPPINGS_STOP": bad})
        with mock.patch.dict(os.environ, {"CLIENT_MAPPINGS_STOP": "0.5"}):
            self.assertEqual(mappings.stop_share(), 0.5)

    def test_a_job_stops_above_the_share_of_the_limit(self):
        self.assertIsNone(mappings.problem(58977, 65530, 0.9))          # 0.9 x 65 530 = 58 977: not above it
        reason = mappings.problem(58978, 65530, 0.9)
        self.assertIn("58978 memory mappings, more than 0.9 of the 65530", reason)
        self.assertIn("continue the run in a new job", reason)
        # nothing known, or switched off: no stop
        for count, most, share in ((None, 65530, 0.9), (60000, None, 0.9), (60000, 65530, 0.0), (60000, 65530, None)):
            self.assertIsNone(mappings.problem(count, most, share), (count, most, share))

    def test_the_numbers_are_read_where_the_system_has_them(self):
        count, most = mappings.regions(), mappings.limit()
        if Path("/proc/self/maps").exists():
            self.assertGreater(count, 0)
        else:                                                            # macOS: nothing counted, nothing stops
            self.assertIsNone(count)
        self.assertTrue(most is None or most > 0)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "max_map_count"
            for text, expected in (("65530\n", 65530), ("0\n", None), ("unlimited\n", None)):
                file.write_text(text)
                with mock.patch.object(mappings, "LIMIT_FILE", str(file)):
                    self.assertEqual(mappings.limit(), expected)
            with mock.patch.object(mappings, "LIMIT_FILE", str(Path(tmp) / "absent")):
                self.assertIsNone(mappings.limit())


if __name__ == "__main__":
    unittest.main()
