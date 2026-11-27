from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TfNetSpectralConvKernelContractTests(unittest.TestCase):
    def test_host_infers_the_fixed_tfnet_output_shape(self):
        source = (ROOT / "op_host" / "tf_net_spectral_conv.cpp").read_text(encoding="utf-8")
        self.assertIn("SetDim(1, 1024)", source)
        self.assertIn("SetDim(2, 13)", source)

    def test_tiling_reserves_both_intermediate_tensors(self):
        source = (ROOT / "op_host" / "tf_net_spectral_conv.cpp").read_text(encoding="utf-8")
        self.assertIn("GetWorkspaceSizes(1)", source)
        self.assertIn("kSpectrumElements", source)
        self.assertIn("kPool1Elements", source)

    def test_kernel_has_complete_fft_conv_pool_pipeline(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv.cpp").read_text(encoding="utf-8")
        self.assertNotIn("TODO", source)
        for stage in ("ComputeRealSpectrum", "ComputeConv1AndPool", "ComputeConv2AndPool"):
            self.assertIn(stage, source)
        self.assertIn("kSpectrumChannels = 257", source)
        self.assertIn("kOutputTime = 13", source)

    def test_front_v2_uses_the_310b1_supported_load_data_contract(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
        self.assertIn("LoadData2DParams aLoadParams", source)
        self.assertIn("LoadData2DParams bLoadParams", source)
        self.assertNotIn("LoadData2DParamsV2", source)

    def test_front_v2_uses_element_units_for_row_major_fixpipe_output_stride(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
        self.assertIn("fixpipeParams.dstStride = kN", source)
        self.assertNotIn("kOutputStrideIn32B", source)

    def test_front_v2_does_not_dereference_optional_static_tiling_payload(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
        self.assertIn("(void)tiling", source)
        self.assertNotIn("GET_TILING_DATA", source)

    def test_front_v3_uses_wider_k_tiles_and_a_bounded_tail(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv_front_v3.cpp").read_text(encoding="utf-8")
        self.assertIn("constexpr uint32_t kTileK = 64U", source)
        self.assertIn("constexpr uint32_t kFullKIterations = kK / kTileK", source)
        self.assertIn("constexpr uint32_t kTailK = kK % kTileK", source)
        self.assertIn("if (kTailK != 0U)", source)
        self.assertIn("ProcessTile(kFullKIterations * kTileK, kTailK, false, mToMte1)", source)
        self.assertIn("params.k = tileK", source)

    def test_front_v3_narrows_nd2nz_uint16_fields_explicitly(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv_front_v3.cpp").read_text(encoding="utf-8")
        self.assertIn("const uint16_t tileK16 = static_cast<uint16_t>(tileK)", source)
        self.assertIn("Nd2NzParams{1, static_cast<uint16_t>(kM), tileK16", source)
        self.assertIn("static_cast<uint16_t>(kM), 1, 0}", source)
        self.assertIn("Nd2NzParams{1, tileK16, kTileN", source)
        self.assertIn("kN, tileK16, 1, 0}", source)

    def test_front_v3_preserves_public_tensor_contract_and_is_separately_registered(self):
        source = (ROOT / "op_kernel" / "tf_net_spectral_conv_front_v3.cpp").read_text(encoding="utf-8")
        host = (ROOT / "op_host" / "tf_net_spectral_conv_front_v3.cpp").read_text(encoding="utf-8")
        kernel_cmake = (ROOT / "op_kernel" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("kM = 64U", source)
        self.assertIn("kK = 1296U", source)
        self.assertIn("kN = 1024U", source)
        self.assertIn("tf_net_spectral_conv_front_v3", source)
        self.assertIn("TFNetSpectralConvFrontV3", host)
        self.assertIn("tf_net_spectral_conv_front_v3_tiling.h", kernel_cmake)
        self.assertIn('include "tf_net_spectral_conv_front_v3_tiling.h"', host)
        self.assertIn("kWindowsShape[] = {1, 64, 1296}", host)
        self.assertIn("kWeightShape[] = {1296, 1024}", host)
        self.assertIn("SetDim(1, 64)", host)
        self.assertIn("SetDim(2, 1024)", host)

    def test_front_v3_has_a_distinct_onnx_parser_registration(self):
        parser = (ROOT / "framework" / "onnx_plugin" / "tf_net_spectral_conv_front_v3_plugin.cc").read_text(encoding="utf-8")
        self.assertIn('REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV3")', parser)
        self.assertIn('customize::1::TFNetSpectralConvFrontV3', parser)
        self.assertIn('ai.onnx::17::TFNetSpectralConvFrontV3', parser)

    def test_front_v4_uses_128_wide_k_tiles_and_handles_the_16_element_tail(self):
        source_path = ROOT / "op_kernel" / "tf_net_spectral_conv_front_v4.cpp"
        self.assertTrue(source_path.is_file(), "FrontV4 kernel must exist as an isolated candidate")
        source = source_path.read_text(encoding="utf-8")
        self.assertIn("constexpr uint32_t kTileK = 128U", source)
        self.assertIn("constexpr uint32_t kFullKIterations = kK / kTileK", source)
        self.assertIn("constexpr uint32_t kTailK = kK % kTileK", source)
        self.assertIn("if (kTailK != 0U)", source)
        self.assertIn("ProcessTile(kFullKIterations * kTileK, kTailK, false, mToMte1)", source)
        self.assertIn("params.k = tileK", source)

    def test_front_v4_keeps_tensor_contract_and_has_separate_host_and_parser_registration(self):
        host_path = ROOT / "op_host" / "tf_net_spectral_conv_front_v4.cpp"
        parser_path = ROOT / "framework" / "onnx_plugin" / "tf_net_spectral_conv_front_v4_plugin.cc"
        self.assertTrue(host_path.is_file(), "FrontV4 host registration must exist")
        self.assertTrue(parser_path.is_file(), "FrontV4 ONNX parser must exist")
        host = host_path.read_text(encoding="utf-8")
        parser = parser_path.read_text(encoding="utf-8")
        self.assertIn("kWindowsShape[] = {1, 64, 1296}", host)
        self.assertIn("kWeightShape[] = {1296, 1024}", host)
        self.assertIn("TFNetSpectralConvFrontV4", host)
        self.assertIn('REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV4")', parser)
        self.assertIn('customize::1::TFNetSpectralConvFrontV4', parser)

    def test_front_v5_uses_eight_128_wide_n_partitions_with_fixed_tensor_shapes(self):
        source_path = ROOT / "op_kernel" / "tf_net_spectral_conv_front_v5.cpp"
        host_path = ROOT / "op_host" / "tf_net_spectral_conv_front_v5.cpp"
        parser_path = ROOT / "framework" / "onnx_plugin" / "tf_net_spectral_conv_front_v5_plugin.cc"
        self.assertTrue(source_path.is_file(), "FrontV5 kernel must exist as an isolated candidate")
        self.assertTrue(host_path.is_file(), "FrontV5 host registration must exist")
        self.assertTrue(parser_path.is_file(), "FrontV5 ONNX parser must exist")
        source = source_path.read_text(encoding="utf-8")
        host = host_path.read_text(encoding="utf-8")
        parser = parser_path.read_text(encoding="utf-8")
        self.assertIn("constexpr uint32_t kBlockCount = 8U", source)
        self.assertIn("constexpr uint32_t kTileN = 128U", source)
        self.assertIn("constexpr uint32_t kTileK = 128U", source)
        self.assertIn("constexpr uint32_t kBlockCount = 8U", host)
        self.assertIn("kWindowsShape[] = {1, 64, 1296}", host)
        self.assertIn("kWeightShape[] = {1296, 1024}", host)
        self.assertIn('REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV5")', parser)

    def test_front_v6_registers_a_separate_ping_pong_candidate(self):
        source_path = ROOT / "op_kernel" / "tf_net_spectral_conv_front_v6.cpp"
        host_path = ROOT / "op_host" / "tf_net_spectral_conv_front_v6.cpp"
        parser_path = ROOT / "framework" / "onnx_plugin" / "tf_net_spectral_conv_front_v6_plugin.cc"
        tiling_path = ROOT / "op_kernel" / "tf_net_spectral_conv_front_v6_tiling.h"

        self.assertTrue(source_path.is_file(), "FrontV6 must be isolated from production candidates")
        self.assertTrue(host_path.is_file(), "FrontV6 requires its own operator registration")
        self.assertTrue(parser_path.is_file(), "FrontV6 requires its own ONNX parser registration")
        self.assertTrue(tiling_path.is_file(), "FrontV6 requires a device-side tiling header")

        source = source_path.read_text(encoding="utf-8")
        host = host_path.read_text(encoding="utf-8")
        parser = parser_path.read_text(encoding="utf-8")
        kernel_cmake = (ROOT / "op_kernel" / "CMakeLists.txt").read_text(encoding="utf-8")

        self.assertIn("constexpr uint32_t kBlockCount = 4U", source)
        self.assertIn("constexpr uint32_t kTileN = 256U", source)
        self.assertIn("a1Buffer0_", source)
        self.assertIn("a1Buffer1_", source)
        self.assertIn("b1Buffer0_", source)
        self.assertIn("b1Buffer1_", source)
        self.assertIn("AllocEventID<HardEvent::MTE2_MTE1>()", source)
        self.assertIn("AllocEventID<HardEvent::MTE1_MTE2>()", source)
        self.assertIn("FetchEventID(HardEvent::M_MTE1)", source)
        self.assertIn("params.unitFlag = 0", source)
        self.assertIn("TFNetSpectralConvFrontV6", host)
        self.assertIn('REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV6")', parser)
        self.assertIn("tf_net_spectral_conv_front_v6_tiling.h", kernel_cmake)
        self.assertIn("kWindowsShape[] = {1, 64, 1296}", host)
        self.assertIn("kWeightShape[] = {1296, 1024}", host)


if __name__ == "__main__":
    unittest.main()
