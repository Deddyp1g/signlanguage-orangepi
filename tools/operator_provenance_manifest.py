#!/usr/bin/env python3
"""Create an offline provenance manifest for the custom Ascend spectral op.

Inputs are read-only. This program does not connect to a board, import ACL,
load an OM, invoke ATC/CMake, or modify source/model/runtime files. Its only
writes are the two deliverables under reports/operator_next_20261014.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable


PROJECT_ROOT = Path(r".")
REPORT_DIR = PROJECT_ROOT / "reports" / "operator_next_20261014"
MANIFEST_NAME = "operator_provenance_manifest.json"
REPORT_NAME = "operator_provenance_report.md"

TARGET_CUSTOM_OM = PROJECT_ROOT / "reports" / "board_om_20261007" / "tfnet_temporal_spectral_v2_custom.om"
STANDARD_OM = PROJECT_ROOT / "reports" / "board_om_20261007" / "tfnet_temporal_spectral_64.om"
TARGET_CUSTOM_OM_SHA256 = "67eef093abd549b4b5fc2795fc252c983de81c0bcfd16e798a4be2ee3d71a129"
PERFORMANCE_CUSTOM_OM_SHA256 = "bb37721636e64371776b5b41c3b14777bf28b39ee811b654a2a1ebbc6d5514eb"

CUSTOM_ONNX_CANDIDATES = (
    PROJECT_ROOT / "npu_models" / "tfnet_temporal_spectral_v2_custom.onnx",
    PROJECT_ROOT / "npu_models" / "corrected_20261007" / "tfnet_temporal_spectral_v2_custom.onnx",
    PROJECT_ROOT / "npu_models" / "corrected_20261007" / "tfnet_temporal_spectral_v2_custom_atc8.onnx",
)
STANDARD_ONNX = PROJECT_ROOT / "npu_models" / "segments" / "tfnet_temporal_spectral_64.onnx"

SOURCE_AND_EVIDENCE_FILES = (
    "ascend_ops/tfnet_spectral_conv_gen/op_kernel/tf_net_spectral_conv_front_v2.cpp",
    "ascend_ops/tfnet_spectral_conv_gen/op_kernel/tf_net_spectral_conv_front_v2_tiling.h",
    "ascend_ops/tfnet_spectral_conv_gen/op_host/tf_net_spectral_conv_front_v2.cpp",
    "ascend_ops/tfnet_spectral_conv_gen/op_host/tf_net_spectral_conv_front_v2_tiling.h",
    "ascend_ops/tfnet_spectral_conv_gen/framework/onnx_plugin/tf_net_spectral_conv_plugin.cc",
    "ascend_ops/tfnet_spectral_conv_gen/framework/onnx_plugin/CMakeLists.txt",
    "ascend_ops/tfnet_spectral_conv_gen/op_host/CMakeLists.txt",
    "ascend_ops/tfnet_spectral_conv_gen/op_kernel/CMakeLists.txt",
    "ascend_ops/tfnet_spectral_conv_gen/CMakeLists.txt",
    "ascend_ops/tfnet_spectral_conv_gen/build.sh",
    "scripts/export_tfnet_spectral_front_v2_custom_onnx.py",
    "scripts/export_tfnet_temporal_spectral_v2_custom_onnx.py",
    "scripts/prepare_tfnet_custom_atc8.py",
    "scripts/convert_tfnet_spectral_v2_board.sh",
    "scripts/convert_tfnet_segments_board.sh",
    "scripts/convert_onnx_to_om.sh",
    "scripts/tfnet_spectral_conv_front_v2_opinfo.json",
    "reports/operator_acceptance_decision_20261014.md",
    "reports/NPU_ITERATION_20261007.md",
    "reports/tfnet_v11_spectral_npu_compare_20261014.json",
    "reports/tfnet_v11_full_compare_diagnostic_20261014.json",
    "reports/tfnet_spectral_conv_benchmark_diagnostic.json",
    "reports/video_smoke_20261007/video_smoke_custom.json",
    "reports/standard_segmented_npu_probe_20261007.json",
)


def rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_matches(actual: str | None, expected: str | None) -> str:
    if not expected:
        return "unbound"
    if not actual:
        return "missing_actual"
    return "match" if actual.lower() == expected.lower() else "mismatch"


def file_record(path: Path, role: str) -> dict[str, Any]:
    path = path.resolve()
    record: dict[str, Any] = {"path": rel(path), "role": role, "exists": path.is_file()}
    if path.is_file():
        stat = path.stat()
        record.update({"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)})
    return record


def existing_unique(paths: Iterable[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve()).casefold()
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def inspect_onnx(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"path": rel(path), "status": "unavailable"}
    if not path.is_file():
        result["status"] = "missing"
        return result
    try:
        import onnx  # type: ignore
    except Exception as exc:  # Optional parser; hashing still works without it.
        result["reason"] = f"onnx import unavailable: {type(exc).__name__}: {exc}"
        return result

    def tensor_info(value: Any) -> dict[str, Any]:
        tensor = value.type.tensor_type
        shape: list[Any] = []
        for dim in tensor.shape.dim:
            shape.append(dim.dim_value if dim.HasField("dim_value") else dim.dim_param or None)
        return {"name": value.name, "shape": shape, "onnx_dtype_enum": tensor.elem_type}

    try:
        model = onnx.load(str(path), load_external_data=False)
        initializers = {
            tensor.name: {"shape": list(tensor.dims), "onnx_dtype_enum": tensor.data_type}
            for tensor in model.graph.initializer
        }
        custom_nodes = []
        for node in model.graph.node:
            if node.domain or node.op_type.startswith("TFNet"):
                custom_nodes.append({
                    "name": node.name,
                    "domain": node.domain,
                    "op_type": node.op_type,
                    "inputs": list(node.input),
                    "outputs": list(node.output),
                    "initializer_inputs": {name: initializers[name] for name in node.input if name in initializers},
                })
        result.update({
            "status": "pass",
            "onnx_version": getattr(onnx, "__version__", "unknown"),
            "ir_version": model.ir_version,
            "producer_name": model.producer_name,
            "graph_name": model.graph.name,
            "opsets": [{"domain": item.domain, "version": item.version} for item in model.opset_import],
            "node_count": len(model.graph.node),
            "inputs": [tensor_info(item) for item in model.graph.input],
            "outputs": [tensor_info(item) for item in model.graph.output],
            "custom_nodes": custom_nodes,
        })
    except Exception as exc:
        result.update({"status": "fail", "reason": f"{type(exc).__name__}: {exc}"})
    return result


def atc_command_templates() -> list[dict[str, Any]]:
    paths = [
        PROJECT_ROOT / "scripts" / "convert_tfnet_spectral_v2_board.sh",
        PROJECT_ROOT / "scripts" / "convert_tfnet_segments_board.sh",
        PROJECT_ROOT / "scripts" / "convert_onnx_to_om.sh",
        PROJECT_ROOT / "reports" / "normal_om_graph.json",
        PROJECT_ROOT / "reports" / "backbone_om_graph.json",
    ]
    matches: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), 1):
            if "atc" in line.lower() and ("--model" in line or "atc.bin" in line):
                matches.append({"path": rel(path), "line": line_number, "text": line.strip()})
    return matches


def source_observations() -> dict[str, Any]:
    kernel_path = PROJECT_ROOT / "ascend_ops/tfnet_spectral_conv_gen/op_kernel/tf_net_spectral_conv_front_v2.cpp"
    host_path = PROJECT_ROOT / "ascend_ops/tfnet_spectral_conv_gen/op_host/tf_net_spectral_conv_front_v2.cpp"
    exporter_path = PROJECT_ROOT / "scripts/export_tfnet_spectral_front_v2_custom_onnx.py"
    kernel = kernel_path.read_text(encoding="utf-8", errors="replace") if kernel_path.is_file() else ""
    host = host_path.read_text(encoding="utf-8", errors="replace") if host_path.is_file() else ""
    exporter = exporter_path.read_text(encoding="utf-8", errors="replace") if exporter_path.is_file() else ""
    constants: dict[str, int] = {}
    for name in ("kM", "kK", "kN", "kBlockCount", "kTileN", "kTileK", "kCubeBlock"):
        match = re.search(rf"constexpr\s+uint32_t\s+{name}\s*=\s*(\d+)", kernel)
        if match:
            constants[name] = int(match.group(1))
    return {
        "front_v2_kernel_constants": constants,
        "host_fixed_four_block_tiling": all(token in host for token in ("kBlockCount", "set_block_count", "SetBlockDim")),
        "exporter_padding_and_slice_evidence": {
            "padded_windows_shape": [1, 64, 1296],
            "logical_windows_shape": [1, 60, 1285],
            "custom_output_shape": [1, 64, 1024],
            "logical_output_after_slice": [1, 60, 1024],
            "exporter_mentions_window_pad_11": "window_pad_k" in exporter and "11" in exporter,
            "exporter_mentions_row_pad_4": "window_pad_time" in exporter and "4" in exporter,
            "exporter_mentions_slice": 'helper.make_node(\n            "Slice"' in exporter,
        },
        "uses_event_id0_waits_in_k_loop": all(token in kernel for token in (
            "SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0)",
            "WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0)",
            "SetFlag<HardEvent::M_MTE1>(EVENT_ID0)",
        )),
    }


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def build_manifest() -> dict[str, Any]:
    source_paths = [PROJECT_ROOT / path for path in SOURCE_AND_EVIDENCE_FILES]
    model_paths = existing_unique([TARGET_CUSTOM_OM, STANDARD_OM, *CUSTOM_ONNX_CANDIDATES, STANDARD_ONNX])
    target_record = file_record(TARGET_CUSTOM_OM, "target_custom_om")
    standard_record = file_record(STANDARD_OM, "standard_reference_om")
    acceptance_path = PROJECT_ROOT / "reports/operator_acceptance_decision_20261014.md"
    compare_path = PROJECT_ROOT / "reports/tfnet_v11_spectral_npu_compare_20261014.json"
    full_compare_path = PROJECT_ROOT / "reports/tfnet_v11_full_compare_diagnostic_20261014.json"
    smoke_path = PROJECT_ROOT / "reports/video_smoke_20261007/video_smoke_custom.json"
    compare = load_json(compare_path)
    full_compare = load_json(full_compare_path)
    smoke = load_json(smoke_path)

    build_out = PROJECT_ROOT / "ascend_ops/tfnet_spectral_conv_gen/build_out"
    opp_packages = sorted(build_out.rglob("*.run")) if build_out.is_dir() else []
    opp_env_files = sorted(build_out.rglob("set_env.bash")) if build_out.is_dir() else []
    opp_version_files = sorted(build_out.rglob("version.info")) if build_out.is_dir() else []
    custom_p50 = full_compare.get("spectral", {}).get("custom", {}).get("p50_ms")
    standard_p50 = full_compare.get("spectral", {}).get("standard", {}).get("p50_ms")
    slowdown_percent = None
    if isinstance(custom_p50, (int, float)) and isinstance(standard_p50, (int, float)) and standard_p50:
        slowdown_percent = (custom_p50 / standard_p50 - 1.0) * 100.0

    return {
        "schema_version": "1.0",
        "audit": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "offline_read_only",
            "project_root": str(PROJECT_ROOT),
            "board_connected": False,
            "npu_loaded": False,
            "production_services_changed": False,
            "output_allow_list": [str(REPORT_DIR), str(PROJECT_ROOT / "tools/operator_provenance_manifest.py")],
        },
        "source_and_evidence_files": [file_record(path, "source_or_evidence") for path in source_paths],
        "model_artifacts": [file_record(path, "model_artifact") for path in model_paths],
        "onnx_graphs": [inspect_onnx(path) for path in [*CUSTOM_ONNX_CANDIDATES, STANDARD_ONNX]],
        "atc_command_templates": atc_command_templates(),
        "opp_provenance": {
            "source_tree_present": (PROJECT_ROOT / "ascend_ops/tfnet_spectral_conv_gen").is_dir(),
            "build_out_present": build_out.is_dir(),
            "package_files": [rel(path) for path in opp_packages],
            "set_env_files": [rel(path) for path in opp_env_files],
            "version_info_files": [rel(path) for path in opp_version_files],
            "package_hash_bound_to_target_om": False,
        },
        "provenance_edges": [
            {
                "from": "source",
                "to": "ONNX",
                "status": "candidate_only",
                "evidence": ["exporter scripts and ONNX files exist and are fingerprinted"],
                "gap": "no saved export command/receipt or source checkpoint hash binds an ONNX candidate to the export",
            },
            {
                "from": "ONNX",
                "to": "ATC",
                "status": "unbound",
                "evidence": ["conversion script templates and candidate ONNX hashes are recorded"],
                "gap": "no ATC log or output manifest records the actual input ONNX SHA-256 for target OM",
            },
            {
                "from": "ATC",
                "to": "OPP",
                "status": "unbound",
                "evidence": ["ONNX parser, host tiling, kernel source, and build scripts exist"],
                "gap": "no built OPP package, package hash, CANN build receipt, or installed version.info is present in the checked operator build tree",
            },
            {
                "from": "OPP",
                "to": "OM",
                "status": "unbound",
                "evidence": ["target OM exists and its local hash is collected"],
                "gap": "target OM has no linked OPP package hash or ATC build receipt",
            },
            {
                "from": "OM",
                "to": "runtime",
                "status": "target_execution_failed_unhashed",
                "evidence": ["custom smoke reports acl.mdl.execute 507011; perf compare identifies a different temporary OM"],
                "gap": "smoke report has no loaded OM SHA-256; successful 100-call comparison OM hash differs from target OM",
            },
        ],
        "target_om_identity": {
            "local_record": target_record,
            "expected_sha256_from_acceptance_report": TARGET_CUSTOM_OM_SHA256,
            "local_hash_matches_report": digest_matches(target_record.get("sha256"), TARGET_CUSTOM_OM_SHA256),
            "candidate_custom_onnx": [file_record(path, "custom_onnx_candidate") for path in CUSTOM_ONNX_CANDIDATES],
            "selected_onnx_candidate": None,
            "atc_invocation": None,
            "opp_package_sha256": None,
            "runtime_perf_om_sha256": PERFORMANCE_CUSTOM_OM_SHA256,
            "runtime_perf_om_matches_target": digest_matches(target_record.get("sha256"), PERFORMANCE_CUSTOM_OM_SHA256),
            "standard_reference_om": standard_record,
        },
        "runtime_evidence": {
            "custom_smoke": {
                "report": rel(smoke_path),
                "result": smoke.get("result"),
                "om_path": smoke.get("spectral_om"),
                "error": smoke.get("error"),
                "loaded_om_sha256": None,
            },
            "spectral_performance": {
                "report": rel(compare_path),
                "custom_om_path": compare.get("custom_om"),
                "custom_om_sha256_from_acceptance_report": PERFORMANCE_CUSTOM_OM_SHA256,
                "custom_p50_ms": compare.get("custom", {}).get("p50_ms"),
                "standard_p50_ms": compare.get("standard", {}).get("p50_ms"),
                "cosine_similarity": compare.get("cosine_similarity"),
            },
            "full_spectral_compare": {
                "report": rel(full_compare_path),
                "custom_p50_ms": custom_p50,
                "standard_p50_ms": standard_p50,
                "slowdown_percent": slowdown_percent,
                "custom_p95_ms": full_compare.get("spectral", {}).get("custom", {}).get("p95_ms"),
                "standard_p95_ms": full_compare.get("spectral", {}).get("standard", {}).get("p95_ms"),
            },
        },
        "source_observations": source_observations(),
        "optimization_hypotheses": [
            {
                "id": "logical_shape_and_tail_mask",
                "proposal": "Use logical windows [1,60,1285] and output [1,60,1024]; handle the 11-element K tail within the Cube tile, avoid 4 padded M rows, and remove the post-op Slice.",
                "evidence": "exporter builds [1,64,1296] from [1,60,1285] and slices the custom output to 60 rows",
                "status": "hypothesis_requires_board_validation",
            },
            {
                "id": "parallel_tile_sweep_and_ping_pong",
                "proposal": "Benchmark (block_count,tile_n)=(4,256),(8,128),(16,64), retain Cube-aligned tile_k=16 initially, and pipeline two A/B staging slots so next-tile transfer overlaps current MMAD.",
                "evidence": "fixed four blocks and N=256; MTE2/MTE1 and M/MMAD waits use EVENT_ID0 inside each K iteration",
                "status": "hypothesis_requires_board_validation_and_resource_check",
            },
            {
                "id": "weight_prepack",
                "proposal": "Compare prepacked 16x16 Cube/NZ-friendly FP16 weights against current ND weights, which are converted to NZ and transposed for L0B each K tile.",
                "evidence": "kernel performs ND-to-NZ DataCopy for each tile; exporter stores the matrix as a row-major FP16 initializer",
                "status": "hypothesis_requires_atc_and_board_validation",
            },
        ],
        "evidence_boundary": {
            "supported_offline": [
                "source/script/model/report file fingerprints and present/missing status",
                "ONNX shape/opset/custom-node metadata when the onnx Python package is available",
                "historical report values and target-vs-performance OM hash comparison",
                "static shape/tiling observations from source",
            ],
            "board_validation_required": [
                "actual ONNX -> ATC -> OPP -> target OM build binding",
                "successful ACL execution of a receipt bound to the target OM SHA-256",
                "numerical equivalence and p50/p95 for each proposed shape/tiling/memory variant",
                "staging runtime receipt containing OM hash, loaded path, process environment, and logs",
            ],
        },
    }


def markdown_report(manifest: dict[str, Any]) -> str:
    target = manifest["target_om_identity"]
    runtime = manifest["runtime_evidence"]
    performance = runtime["full_spectral_compare"]
    local_hash = target["local_record"].get("sha256", "missing")
    slowdown = performance["slowdown_percent"]
    slowdown_text = f"{slowdown:.2f}%" if isinstance(slowdown, (int, float)) else "unavailable"
    constants = manifest["source_observations"]["front_v2_kernel_constants"]
    candidates = target["candidate_custom_onnx"]

    lines = [
        "# Ascend 算子离线 provenance 审计（2026-10-14）",
        "",
        "本报告由 `tools/operator_provenance_manifest.py` 离线生成。脚本只读取本机源文件、模型和报告；不连接板端、不加载 NPU、不运行 ATC/CMake、不改生产服务。",
        "",
        "## 结论",
        "",
        f"目标 custom OM 本机副本 SHA-256 为 `{local_hash}`，与验收报告记录的 `67eef093…71a129` 比对结果为 `{target['local_hash_matches_report']}`。但没有材料把该 OM 精确绑定到某一个 custom ONNX、实际 ATC 调用或 OPP 包。",
        "",
        f"现有 100 次 spectral 对照使用临时 OM `bb3772…d5514eb`，它与目标 OM 的 hash 比对为 `{target['runtime_perf_om_matches_target']}`。完整对照记录 custom p50 `{performance['custom_p50_ms']} ms`、standard p50 `{performance['standard_p50_ms']} ms`，custom 慢约 `{slowdown_text}`；这是临时 OM 的性能事实，不能归因给 67eef…71a129。",
        "",
        f"目标 custom smoke 记录 `{runtime['custom_smoke']['error']}`，结果 `{runtime['custom_smoke']['result']}`；该 JSON 没有加载文件 SHA-256。",
        "",
        "## source → ONNX → ATC → OPP → OM → runtime",
        "",
        "| 边 | 结论 | 证据缺口 |",
        "|---|---|---|",
    ]
    for edge in manifest["provenance_edges"]:
        lines.append(f"| {edge['from']} → {edge['to']} | `{edge['status']}` | {edge['gap']} |")
    lines.extend([
        "",
        "源码、导出/转换脚本、ONNX candidate、目标 OM 和历史报告均已写入 JSON manifest 的 SHA-256/大小/mtime 记录。ONNX parser 可用时，manifest 同时记录 IR/opset、输入输出 shape 与 custom-node initializer shape。",
        "",
        "### Custom ONNX 候选",
        "",
        "候选只表示文件存在和已指纹化，不表示选定为目标 OM 输入：",
        "",
    ])
    for record in candidates:
        lines.append(f"- `{record['path']}`：exists=`{record['exists']}`，size=`{record.get('size_bytes')}`，SHA-256=`{record.get('sha256', 'missing')}`")
    lines.extend([
        "",
        "ATC8 派生 ONNX 的存在及时间顺序不能替代 ATC build receipt；无法判断目标 OM 使用哪个候选。OPP 源码可见，但当前 build_out 下没有 package、`set_env.bash` 或 `version.info`，也没有 package hash。",
        "",
        "## 性能证据与边界",
        "",
        f"- 完整诊断 spectral：custom p50 `{performance['custom_p50_ms']} ms`、p95 `{performance['custom_p95_ms']} ms`；standard p50 `{performance['standard_p50_ms']} ms`、p95 `{performance['standard_p95_ms']} ms`。",
        f"- 慢化比例按 `(custom_p50 / standard_p50 - 1) × 100` 计算，为 `{slowdown_text}`。",
        f"- custom smoke JSON：`{runtime['custom_smoke']['error']}`，但没有加载时 hash。",
        "- 由于性能对照和 smoke 都没有绑定目标 OM 的 SHA-256，不能声称目标 OM 已成功执行或测得慢化 5.2%。",
        "",
        "## 具体 shape / tiling / 内存优化假设",
        "",
        f"当前 FrontV2 常量：`M={constants.get('kM')}, K={constants.get('kK')}, N={constants.get('kN')}, block_count={constants.get('kBlockCount')}, tile_n={constants.get('kTileN')}, tile_k={constants.get('kTileK')}`。",
        "",
        "1. 形状：导出图把逻辑 `[1,60,1285]` pad 到 `[1,64,1296]`，custom op 输出 `[1,64,1024]` 后再 Slice 回 60 行。改成逻辑 `[1,60,1285] → [1,60,1024]` 接口，仅在本地 tile 掩码 K 尾部，跳过 4 个 padded M 行和 11 个 padded K 元素，并删除 Slice。",
        "2. Tiling：当前 `4×N256` 分区。先测 `(block_count,tile_n)=(4,256),(8,128),(16,64)`，保持 `tile_k=16` 隔离并行度影响；再试 `tile_k=32`。每种配置由 310B1 编译结果确认 L0/L1/寄存器资源合规。",
        "3. 内存流水：当前 A/B staging 每轮在 `EVENT_ID0` 等待搬运和 MMAD 完成。加入 ping-pong buffer，让下一 tile 的 MTE2/MTE1 搬运覆盖当前 tile 的 MMAD；用设备 profiling 验证重叠。",
        "4. 权重布局：当前 ND 权重每个 K tile 都做 ND→NZ DataCopy 并转置进 L0B。比较离线预打包 16×16 Cube/NZ FP16 权重与当前路径，同时更新 ONNX/OPP format contract 并验证 ATC 接受。",
        "",
        "这些是由源码推导的实验方向，不是已测优化，也不承诺消除 5.2% 慢化。需要同输入、同 standard OM、同 repeat，并记录加载文件 hash 的板端 A/B 才能判定收益。",
        "",
        "## 哪些结论有证据，哪些待板端验证",
        "",
        "离线有证据：文件指纹、ONNX 图元数据（若 onnx 包可用）、转换脚本模板、源码形状/tiling、报告中的延迟/数值、runtime 报告的错误码，以及当前未找到的本地 OPP package/build receipt。",
        "",
        "板端资源恢复后才可证实：目标 OM 对应的 ONNX/ATC/OPP package hash；同 hash OM 能否稳定 ACL 执行；优化候选的误差、p50/p95 和资源占用；runtime receipt 是否贯穿到目标 OM。",
        "",
        "## 重跑",
        "",
        "```powershell",
        "python tools/operator_provenance_manifest.py",
        "```",
        "",
        "重跑只更新本目录中的 `operator_provenance_manifest.json` 与 `operator_provenance_report.md`。",
        "",
    ])
    return "\n".join(lines)


def write_outputs(manifest: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    resolved_output = output_dir.resolve()
    if resolved_output != REPORT_DIR.resolve():
        raise ValueError(f"refusing to write outside the allow-listed report directory: {resolved_output}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_NAME
    report_path = output_dir / REPORT_NAME
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(markdown_report(manifest), encoding="utf-8")
    return manifest_path, report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    manifest = build_manifest()
    manifest_path, report_path = write_outputs(manifest, args.output_dir)
    print(json.dumps({"manifest": str(manifest_path), "report": str(report_path), "mode": "offline_read_only"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
