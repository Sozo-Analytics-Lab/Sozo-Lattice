import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_r5 import read_export  # noqa: E402

LABELS = "submission_id,photo_file,item,marking_as_written,resin_family,legible,notes,lead_marking_as_read,lead_resin_family,lead_legible,verified_at,status,created_at,sha256_upload,sha256_stored,contributor\n" \
         "a1,a1.jpg,bucket,>PP<,Not sure,True,,>PP<,PP,True,2026-12-10,pending,2026-12-10,x,,y\n"


def export(labels: str) -> str:
    f = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("labels.csv", labels)
        z.writestr("photos/a1.jpg", b"jpeg")
    return f.name


class R5LockTests(unittest.TestCase):
    def setUp(self):
        self.committed = Path(tempfile.mkdtemp()) / "labels.csv"
        self.committed.write_text(LABELS, encoding="utf-8")

    def test_matching_labels_load(self):
        _, rows, sha = read_export(export(LABELS), self.committed)
        self.assertEqual(rows[0]["lead_resin_family"], "PP")
        self.assertEqual(len(sha), 64)

    def test_changed_labels_stop_the_run(self):
        with self.assertRaises(SystemExit):
            read_export(export(LABELS.replace(",PP,True", ",PE,True")), self.committed)

    def test_missing_commit_stops_the_run(self):
        with self.assertRaises(SystemExit):
            read_export(export(LABELS), self.committed.parent / "absent.csv")


if __name__ == "__main__":
    unittest.main()
