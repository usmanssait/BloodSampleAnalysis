"""
Microscopic Blood Cell Counter & Anomaly Detector
Automated Unit & Integration Test Suite

Student: Usman Sait | Roll No. 16 | Div B | Batch T5
College: K. J. Somaiya Institute of Technology
Subject: Image & Video Processing Mini Project

Run tests using standard Python unittest:
    python test_suite.py
or:
    python -m unittest test_suite.py
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
import cv2

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from processing import (
    load_and_validate_image,
    run_pipeline,
    export_results
)
from classification import (
    classify_cell_rule_based,
    classify_records,
    get_classification_mode,
    CLASS_NORMAL_RBC,
    CLASS_ABNORMAL_RBC,
    CLASS_WBC,
    CLASS_PLATELET,
    CLASS_UNKNOWN
)
from generate_sample import generate_synthetic_blood_smear


class TestBloodCellCounterAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Generate a deterministic synthetic blood smear for testing."""
        cls.test_image = generate_synthetic_blood_smear(width=800, height=600, seed=42)
        cls.test_dir = os.path.join(os.path.dirname(__file__), "test_output")
        os.makedirs(cls.test_dir, exist_ok=True)
        cls.temp_image_path = os.path.join(cls.test_dir, "temp_test_smear.jpg")
        cv2.imwrite(cls.temp_image_path, cls.test_image)

    @classmethod
    def tearDownClass(cls):
        """Clean up generated test output files."""
        if os.path.exists(cls.temp_image_path):
            try:
                os.remove(cls.temp_image_path)
            except OSError:
                pass
        if os.path.exists(cls.test_dir):
            try:
                for f in os.listdir(cls.test_dir):
                    os.remove(os.path.join(cls.test_dir, f))
                os.rmdir(cls.test_dir)
            except OSError:
                pass

    def test_01_image_loading_and_validation(self):
        """Verify load_and_validate_image correctly decodes images and catches invalid files."""
        # Valid test image
        bgr, w, h, c, err = load_and_validate_image(self.temp_image_path)
        self.assertIsNone(err, "Valid image should load without error")
        self.assertIsNotNone(bgr)
        self.assertEqual(w, 800)
        self.assertEqual(h, 600)
        self.assertEqual(c, 3)

        # Non-existent file
        bgr_fake, _, _, _, err_fake = load_and_validate_image("non_existent_file.xyz")
        self.assertIsNotNone(err_fake, "Missing file must return an error message")
        self.assertIsNone(bgr_fake)

    def test_02_pipeline_execution_and_stage_outputs(self):
        """Verify the 7-stage pipeline runs and returns all required intermediate dictionaries."""
        res = run_pipeline(self.test_image, clip_limit=2.0, dist_thresh_ratio=0.52, min_cell_area=35)
        
        self.assertIn('stages', res)
        self.assertIn('records', res)
        self.assertIn('dataframe', res)
        self.assertIn('summary', res)
        self.assertIn('overlay_rgb', res)

        stages = res['stages']
        required_stages = ['1_original', '2_enhanced', '3_binary', '4_morph', '5_distance', '6_watershed', '7_overlay']
        for stage_key in required_stages:
            self.assertIn(stage_key, stages, f"Pipeline must generate stage: {stage_key}")
            self.assertIsInstance(stages[stage_key], np.ndarray)
            self.assertEqual(len(stages[stage_key].shape), 3, "Stages must be 3-channel RGB for display")

    def test_03_watershed_cell_detection_counts(self):
        """Verify that cell count detection is realistic and robust on the synthetic smear."""
        res = run_pipeline(self.test_image, clip_limit=2.0, dist_thresh_ratio=0.52, min_cell_area=35)
        records = res['records']
        summary = res['summary']

        self.assertGreater(len(records), 15, "Should detect cells on standard slide")
        self.assertEqual(len(records), summary['total_cells'])
        self.assertGreater(summary['normal_rbc_count'], 10, "Should detect standard normal RBCs")
        self.assertGreater(summary['abnormal_rbc_count'], 0, "Should detect irregular/sickle candidates")

    def test_04_morphological_classification_rules(self):
        """Verify rule-based cell classification logic against known boundary conditions."""
        # 1. Normal RBC profile
        norm_rec = {
            'area': 600.0,
            'circularity': 0.88,
            'aspect_ratio': 1.12,
            'solidity': 0.95,
            'mean_s': 25.0,
            'mean_v': 180.0,
            'mean_r': 210.0,
            'mean_g': 120.0,
            'mean_b': 120.0
        }
        cls_name, is_anom, reason = classify_cell_rule_based(norm_rec)
        self.assertEqual(cls_name, CLASS_NORMAL_RBC)
        self.assertFalse(is_anom)
        self.assertEqual(reason, "")

        # 2. Elongated Sickle / Elliptical Anomaly
        abn_rec = {
            'area': 550.0,
            'circularity': 0.42,      # Below cutoff 0.52
            'aspect_ratio': 2.35,     # Above cutoff 1.95
            'solidity': 0.90,
            'mean_s': 28.0,
            'mean_v': 175.0,
            'mean_r': 205.0,
            'mean_g': 115.0,
            'mean_b': 115.0
        }
        cls_name, is_anom, reason = classify_cell_rule_based(abn_rec)
        self.assertEqual(cls_name, CLASS_ABNORMAL_RBC)
        self.assertTrue(is_anom)
        self.assertIn("High aspect ratio", reason)

        # 3. WBC Leukocyte (Large + Giemsa-stained violet chromatin)
        wbc_rec = {
            'area': 1600.0,           # > 1000
            'circularity': 0.82,
            'aspect_ratio': 1.15,
            'solidity': 0.94,
            'mean_s': 45.0,
            'mean_v': 140.0,
            'mean_r': 140.0,
            'mean_g': 95.0,
            'mean_b': 145.0,          # Chromatin blue > green + 15
            'min_intensity': 100.0    # Dark chromatin evidence required by the rule
        }
        cls_name, is_anom, _ = classify_cell_rule_based(wbc_rec)
        self.assertEqual(cls_name, CLASS_WBC)
        self.assertFalse(is_anom)

        # 4. Small Platelet (Thrombocyte fragment)
        plt_rec = {
            'area': 65.0,             # 20 <= area < 160
            'circularity': 0.75,
            'aspect_ratio': 1.20,
            'solidity': 0.91,
            'mean_s': 40.0,
            'mean_v': 150.0,
            'mean_r': 160.0,
            'mean_g': 100.0,
            'mean_b': 140.0
        }
        cls_name, is_anom, _ = classify_cell_rule_based(plt_rec)
        self.assertEqual(cls_name, CLASS_PLATELET)
        self.assertFalse(is_anom)

    def test_05_csv_and_report_export(self):
        """Verify that export_results successfully generates CSVs and Matplotlib plots."""
        res = run_pipeline(self.test_image, clip_limit=2.0, dist_thresh_ratio=0.52, min_cell_area=35)
        export_out = os.path.join(self.test_dir, "results")
        
        exported = export_results(res['dataframe'], res['summary'], output_dir=export_out)
        self.assertTrue(os.path.exists(exported['cell_csv']))
        self.assertTrue(os.path.exists(exported['summary_csv']))
        self.assertTrue(os.path.exists(exported['histogram_plot']))

        # Verify CSV readability
        df_read = pd.read_csv(exported['cell_csv'])
        self.assertEqual(len(df_read), res['summary']['total_cells'])
        self.assertIn('circularity', df_read.columns)
        self.assertIn('aspect_ratio', df_read.columns)
        self.assertIn('class', df_read.columns)

    def test_06_deterministic_reproducibility(self):
        """Verify that identical input image and parameters yield 100% identical outputs."""
        res1 = run_pipeline(self.test_image, clip_limit=2.0, dist_thresh_ratio=0.52, min_cell_area=35)
        res2 = run_pipeline(self.test_image, clip_limit=2.0, dist_thresh_ratio=0.52, min_cell_area=35)
        
        self.assertEqual(res1['summary']['total_cells'], res2['summary']['total_cells'])
        self.assertEqual(res1['summary']['normal_rbc_count'], res2['summary']['normal_rbc_count'])
        self.assertEqual(res1['summary']['abnormal_rbc_count'], res2['summary']['abnormal_rbc_count'])
        self.assertEqual(res1['summary']['wbc_count'], res2['summary']['wbc_count'])
        self.assertEqual(res1['summary']['platelet_count'], res2['summary']['platelet_count'])


def run_tests():
    print("=" * 72)
    print("🔬 MICROSCOPIC BLOOD CELL COUNTER - AUTOMATED UNIT TEST SUITE")
    print("   Author: Usman Sait | Roll No. 16 | Div B | Batch T5")
    print("   College: K. J. Somaiya Institute of Technology")
    print("=" * 72)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestBloodCellCounterAlgorithms)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
