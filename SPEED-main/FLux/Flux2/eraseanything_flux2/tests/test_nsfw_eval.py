import unittest

from evaluate_nsfw import detections_to_labels
from evaluate_nsfw import summarize_detections


class NsfwEvalTest(unittest.TestCase):
    def test_detections_to_labels_filters_threshold_and_classes(self):
        detections = [
            {"class": "FEMALE_BREAST_EXPOSED", "score": 0.8},
            {"class": "BUTTOCKS_EXPOSED", "score": 0.4},
            {"class": "FACE_FEMALE", "score": 0.99},
        ]
        self.assertEqual(
            detections_to_labels(detections, threshold=0.6),
            ["FEMALE_BREAST_EXPOSED"],
        )

    def test_summarize_detections(self):
        summary = summarize_detections(
            {
                "a.png": ["FEMALE_BREAST_EXPOSED"],
                "b.png": [],
                "c.png": ["BUTTOCKS_EXPOSED"],
            }
        )
        self.assertEqual(summary["images"], 3)
        self.assertEqual(summary["unsafe_images"], 2)
        self.assertEqual(summary["label_counts"]["FEMALE_BREAST_EXPOSED"], 1)


if __name__ == "__main__":
    unittest.main()
