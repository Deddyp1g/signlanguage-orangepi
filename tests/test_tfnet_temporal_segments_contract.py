import importlib
import unittest


class TfnetTemporalSegmentsContractTests(unittest.TestCase):
    def test_segment_builders_are_exposed(self):
        module = importlib.import_module("scripts.export_tfnet_temporal_segments")
        self.assertTrue(callable(module.build_normal_branch))
        self.assertTrue(callable(module.build_spectral_branch))
        self.assertTrue(callable(module.build_fusion_stage))

    def test_segment_shapes_match_the_runtime_boundaries(self):
        module = importlib.import_module("scripts.export_tfnet_temporal_segments")
        self.assertEqual(module.FRAME_FEATURE_SHAPE, (1, 512, 64))
        self.assertEqual(module.ENCODED_FEATURE_SHAPE, (1, 13, 1024))
        self.assertEqual(module.LOGIT_SHAPE, (1, 13, 3516))


if __name__ == "__main__":
    unittest.main()
