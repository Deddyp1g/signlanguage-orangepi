import importlib
import unittest


class TfnetTemporalExportContractTests(unittest.TestCase):
    def test_fused_spectral_conv_reference_matches_full_spectrum_conv(self):
        torch = importlib.import_module("torch")
        ops = importlib.import_module("scripts.tfnet_operator_reference")
        torch.manual_seed(23)
        features = torch.randn(1, 512, 64)
        conv = torch.nn.Conv1d(512, 1024, 5).eval()
        full_spectrum = torch.fft.fft(
            features.transpose(1, 2), dim=-1, norm="forward"
        ).abs().transpose(1, 2)
        expected = conv(full_spectrum)
        actual = ops.fused_spectral_conv_reference(features, conv)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

    def test_folded_spectral_conv_matches_full_spectrum_stage(self):
        torch = importlib.import_module("torch")
        module = importlib.import_module("scripts.export_tfnet_temporal_onnx")
        torch.manual_seed(29)
        conv = torch.nn.Sequential(
            torch.nn.Conv1d(512, 1024, 5), torch.nn.BatchNorm1d(1024), torch.nn.ReLU()
        ).eval()
        folded = module.FoldedSpectralConv1d(conv).eval()
        features = torch.randn(1, 512, 64)
        full = torch.fft.fft(features.transpose(1, 2), dim=-1, norm="forward").abs().transpose(1, 2)
        reduced = module.ReducedSpectralMagnitude512()(features)
        expected = conv(full)
        actual = folded(reduced)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

    def test_export_stage_matches_original_two_branch_temporal_forward(self):
        torch = importlib.import_module("torch")
        module = importlib.import_module("scripts.export_tfnet_temporal_onnx")

        class ConvStage(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.Conv1d(512, 1024, 5), torch.nn.BatchNorm1d(1024),
                    torch.nn.ReLU(), torch.nn.MaxPool1d(2),
                    torch.nn.Conv1d(1024, 1024, 5), torch.nn.BatchNorm1d(1024),
                    torch.nn.ReLU(), torch.nn.MaxPool1d(2),
                )

            def forward(self, features, _lengths=None):
                return {"visual_feat": self.layers(features)}

        class TemporalStage(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = torch.nn.LSTM(1024, 512, 2, bidirectional=True)

            def forward(self, sequence, lengths):
                packed = torch.nn.utils.rnn.pack_padded_sequence(sequence, lengths)
                output, _ = self.rnn(packed)
                return {"predictions": torch.nn.utils.rnn.pad_packed_sequence(output)[0]}

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1d = ConvStage()
                self.conv1d1 = ConvStage()
                self.temporal_model = TemporalStage()
                self.temporal_model1 = TemporalStage()
                self.classifier55 = torch.nn.Linear(1024, 9)

        torch.manual_seed(17)
        model = FakeModel().eval()
        stage = module.build_temporal_stage(model, vocabulary_size=9)
        features = torch.randn(module.TEMPORAL_INPUT_SHAPE)
        lengths = torch.tensor([13], dtype=torch.long)

        normal = model.conv1d(features)["visual_feat"].permute(2, 0, 1)
        fft = torch.fft.fft(features.transpose(1, 2), dim=-1, norm="forward").abs().transpose(1, 2)
        spectral = model.conv1d1(fft)["visual_feat"].permute(2, 0, 1)
        normal = model.temporal_model(normal, lengths)["predictions"]
        spectral = model.temporal_model1(spectral, lengths)["predictions"]
        expected = model.classifier55(normal + spectral).permute(1, 0, 2)
        actual = stage(features)

        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_fixed_spectral_magnitude_matches_original_fft(self):
        torch = importlib.import_module("torch")
        module = importlib.import_module("scripts.export_tfnet_temporal_onnx")

        transform = module.FixedSpectralMagnitude512()
        source = torch.randn(1, 512, 64)
        expected = torch.fft.fft(
            source.transpose(1, 2), dim=-1, norm="forward"
        ).abs().transpose(1, 2)

        actual = transform(source)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_temporal_stage_declares_fixed_shapes_and_npu_only_contract(self):
        module = importlib.import_module("scripts.export_tfnet_temporal_onnx")

        self.assertEqual(module.TEMPORAL_INPUT_SHAPE, (1, 512, 64))
        self.assertEqual(module.TEMPORAL_OUTPUT_TIME, 13)
        self.assertTrue(callable(module.build_temporal_stage))

    def test_export_uses_legacy_tracer_for_tfnet_deepcopy_compatibility(self):
        source = importlib.import_module("inspect").getsource(
            importlib.import_module("scripts.export_tfnet_temporal_onnx").export_onnx
        )
        self.assertIn("dynamo=False", source)

    def test_temporal_stage_exports_one_input_and_finite_logits(self):
        torch = importlib.import_module("torch")
        module = importlib.import_module("scripts.export_tfnet_temporal_onnx")

        class FakeBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1d = torch.nn.Sequential(
                    torch.nn.Conv1d(512, 1024, 5), torch.nn.ReLU(),
                    torch.nn.MaxPool1d(2), torch.nn.Conv1d(1024, 1024, 5),
                    torch.nn.ReLU(), torch.nn.MaxPool1d(2),
                )
                self.conv1d1 = torch.nn.Sequential(
                    torch.nn.Conv1d(512, 1024, 5), torch.nn.ReLU(),
                    torch.nn.MaxPool1d(2), torch.nn.Conv1d(1024, 1024, 5),
                    torch.nn.ReLU(), torch.nn.MaxPool1d(2),
                )
                self.temporal_model = torch.nn.LSTM(1024, 512, 2, bidirectional=True)
                self.temporal_model1 = torch.nn.LSTM(1024, 512, 2, bidirectional=True)
                self.classifier55 = torch.nn.Linear(1024, 9)

        stage = module.build_temporal_stage(FakeBackbone(), vocabulary_size=9)
        output = stage(torch.zeros(module.TEMPORAL_INPUT_SHAPE))

        self.assertEqual(tuple(output.shape), (1, module.TEMPORAL_OUTPUT_TIME, 9))
        self.assertTrue(torch.isfinite(output).all().item())


if __name__ == "__main__":
    unittest.main()
