import importlib
import unittest


class TfnetFusedTemporalReferenceTests(unittest.TestCase):
    def test_fused_frontend_matches_original_temporal_conv_in_eval_mode(self):
        torch = importlib.import_module("torch")
        ops = importlib.import_module("scripts.tfnet_fused_temporal_reference")

        torch.manual_seed(101)
        original = torch.nn.Sequential(
            torch.nn.Conv1d(512, 1024, 5),
            torch.nn.BatchNorm1d(1024),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(1024, 1024, 5),
            torch.nn.BatchNorm1d(1024),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
        ).eval()
        fused = ops.FusedSpectralTemporalFrontend.from_temporal_conv(original).eval()
        features = torch.randn(1, 512, 64)

        full = torch.fft.fft(features.transpose(1, 2), dim=-1, norm="forward").abs()
        expected = original(full.transpose(1, 2))
        actual = fused(features)

        self.assertEqual(tuple(actual.shape), (1, 1024, 13))
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=3e-5)

    def test_fused_frontend_has_static_contract_and_folded_parameters(self):
        torch = importlib.import_module("torch")
        ops = importlib.import_module("scripts.tfnet_fused_temporal_reference")

        original = torch.nn.Sequential(
            torch.nn.Conv1d(512, 1024, 5), torch.nn.BatchNorm1d(1024),
            torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(1024, 1024, 5), torch.nn.BatchNorm1d(1024),
            torch.nn.ReLU(), torch.nn.MaxPool1d(2),
        ).eval()
        fused = ops.FusedSpectralTemporalFrontend.from_temporal_conv(original)

        self.assertEqual(ops.FUSED_INPUT_SHAPE, (1, 512, 64))
        self.assertEqual(ops.FUSED_OUTPUT_SHAPE, (1, 1024, 13))
        self.assertEqual(tuple(fused.conv1_weight.shape), (1024, 257, 5))
        self.assertEqual(tuple(fused.conv2_weight.shape), (1024, 1024, 5))
        self.assertEqual(tuple(fused.dft_cosine.shape), (257, 512))


if __name__ == "__main__":
    unittest.main()
