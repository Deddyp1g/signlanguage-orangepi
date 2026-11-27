from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL_ROOT = ROOT / "ascend_ops" / "tfnet_spectral_conv_gen"


def test_front_v2_host_declares_fixed_matmul_contract_and_four_blocks():
    source = (KERNEL_ROOT / "op_host" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert "TFNetSpectralConvFrontV2" in source
    assert "return context->SetBlockDim(kBlockCount)" in source
    assert "kWindowsShape[] = {1, 64, 1296}" in source
    assert "kWeightShape[] = {1296, 1024}" in source
    assert "output->SetDim(1, 64)" in source
    assert "output->SetDim(2, 1024)" in source
    assert "kBlockCount = 4" in source


def test_front_v2_kernel_uses_cube_mmad_and_n_axis_block_split():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert "KernelTfNetSpectralConvFrontV2" in source
    assert "Mmad" in source
    assert "DataCopy" in source
    assert "LoadData" in source
    assert "Fixpipe" in source
    assert "GetBlockIdx" in source
    assert "GetValue" not in source
    assert "SetValue" not in source
    assert "kBlockCount = 4" in source


def test_front_v2_kernel_registers_per_block_weight_and_output_windows():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert "weightGm_.SetGlobalBuffer(" in source
    assert "outputGm_.SetGlobalBuffer(" in source
    assert "weightGm_.SetGlobalBuffer(\n            reinterpret_cast<__gm__ half*>(weight) + block * kTileN, kK * kN);" in source
    assert "outputGm_.SetGlobalBuffer(\n            reinterpret_cast<__gm__ half*>(output) + block * kTileN, kM * kN);" in source


def test_front_v2_kernel_uses_one_l1_allocator_for_a_and_b_tiles():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert source.count("LocalMemAllocator<Hardware::L1>") == 1
    assert "LocalTensor<half> a1_local = l1_allocator.Alloc" in source
    assert "LocalTensor<half> b1_local = l1_allocator.Alloc" in source


def test_front_v2_kernel_global_views_cover_full_row_stride():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    # Column tiles are strided by the full row width in GM.  The GlobalTensor
    # view therefore has to cover the full matrix span, not only tile elements.
    assert "kK * kN);" in source
    assert "kM * kN);" in source
    assert "kK * kTileN);" not in source
    assert "reinterpret_cast<__gm__ half*>(output) + block * kTileN, kM * kTileN);" not in source


def test_front_v2_kernel_marks_intermediate_and_final_k_accumulation():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert "kK / kTileK" in source
    assert "k_iter + 1 == kK / kTileK ? 3 : 2" in source


def test_front_v2_kernel_initializes_soc_state_before_cube_work():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    entry = source[source.index("extern \"C\" __global__"):]
    assert "InitSocState();" in entry


def test_front_v2_kernel_selects_c310_fixpipe_and_310_load_layout():
    source = (KERNEL_ROOT / "op_kernel" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert "using namespace AscendC::Reg;" in source
    assert "FixpipeParamsC310<CO2Layout::ROW_MAJOR>" in source
    assert "__CCE_AICORE__" in source
    assert "LoadData2DParams{" in source
    assert "LoadData2DParamsV2" in source
    assert "LoadData(a2_local, a1_local, a_load_params)" in source
    assert "LoadData(b2_local, b1_local, b_load_params)" in source
    assert "QuantMode_t::QF322F16_PRE" in source


def test_front_v2_opinfo_matches_graph_custom_domain():
    source = (KERNEL_ROOT / "op_host" / "tf_net_spectral_conv_front_v2.cpp").read_text(encoding="utf-8")
    assert "class TFNetSpectralConvFrontV2" in source
    assert 'Input("windows")' in source
    assert 'Input("weight")' in source
    assert 'Input("bias")' not in source
