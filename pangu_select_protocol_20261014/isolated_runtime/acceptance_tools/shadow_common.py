"""Offline-safe contract/provider adapters. Importing never contacts a service."""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import types
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
MODEL = "openPangu-Embedded-1B-V1.1"
SAMPLES = ("test00057", "00116", "00155", "00157")
DEPLOYMENT = Path("external/deployment")
BOARD_PROJECT = Path("/opt/signlanguage-orangepi")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def percentile(values, q):
    values = sorted(value for value in values if finite(value))
    if not values:
        return None
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return round(values[lower] + (values[upper] - values[lower]) * (position - lower), 3)


def stats(values):
    values = [value for value in values if finite(value)]
    return {"n": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95)}


def request_json(url, *, payload=None, timeout=240):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    # Loopback traffic must not use a proxy from the shell environment.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        data = response.read(2 * 1024 * 1024 + 1)
        if len(data) > 2 * 1024 * 1024:
            raise ValueError("HTTP JSON exceeds 2 MiB")
        try:
            value = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            value = {"unparsed_body": data[:512].decode("utf-8", errors="replace")}
        return response.status, value


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ProviderAdapter:
    """Load the integrated provider without importing main/pipeline or NPU models.

    Accept both the existing short_protocol flag and the new protocol argument.
    Canonical select JSON is converted losslessly to its K/H decision because
    older server snapshots normalize the wire content while _accept expects K/H.
    The raw model output is validated separately; this is an explicit adapter.
    """

    def __init__(self, root, *, select_path=None, require_select=True):
        root = Path(root).resolve()
        provider_file = root / "signserver" / "providers.py"
        if not provider_file.is_file():
            raise ValueError(f"provider missing: {provider_file}")
        tag = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        package_name = "shadow_signserver_" + tag
        package = types.ModuleType(package_name)
        package.__path__ = [str(root / "signserver")]
        sys.modules[package_name] = package
        self.module = importlib.import_module(package_name + ".providers")
        self.contract = importlib.import_module(package_name + ".rewrite_contract")
        short_path = next((path for path in (root / "pangu_short_protocol.py", root / "pangu" / "pangu_short_protocol.py") if path.is_file()), None)
        select_path = Path(select_path) if select_path else next((path for path in (root / "select_protocol.py", root / "pangu" / "select_protocol.py") if path.is_file()), None)
        if require_select and (short_path is None or select_path is None):
            raise ValueError("short/select parsers must exist; use the integrated source tree")
        self.short = load_source(short_path, "pangu_short_protocol") if require_select else None
        self.select = load_source(select_path, "select_protocol") if require_select else None
        self.service = self.module.ProviderService({
            "LOCAL_LLM_MODEL": MODEL, "LOCAL_REWRITE_PROTOCOL": "short_v1",
            "REWRITE_PROVIDER": "local", "TTS_PROVIDER": "disabled",
        })
        self.accept_parameters = inspect.signature(self.service._accept).parameters
        if require_select and "select_protocol" not in inspect.signature(self.service._prompt).parameters:
            raise ValueError("integrated provider._prompt lacks select_protocol; wait for integration")
        sources = (provider_file, root / "signserver" / "rewrite_contract.py", root / "signserver" / "controlled_insertions.py")
        if require_select:
            sources += (short_path, select_path)
        self.provenance = {str(path): digest(path) for path in sources}

    def base(self, source):
        output = self.service._base_result(copy.deepcopy(source))
        # Exactly the provider's token-derived uncertainty, not historical rewrite metadata.
        output["generated_sentence"] = output["recognized_text"]
        for key in list(output):
            if key.startswith("rewrite_") or key.startswith("audio_"):
                output.pop(key)
        return output

    def payload(self, source, arm):
        if arm not in ("short_v1", "select_v1"):
            raise ValueError("unknown arm")
        output = self.base(source)
        return {
            "model": MODEL, "stream": False, "temperature": 0,
            "max_tokens": 4 if arm == "select_v1" else self.service.short_rewrite_max_tokens,
            "protocol": arm,
            "messages": [
                {"role": "system", "content": self.service._prompt(short_protocol=True, select_protocol=arm == "select_v1")},
                {"role": "user", "content": json.dumps(self.service._compact_input(output), ensure_ascii=False)},
            ],
        }

    def decode(self, content, arm, output):
        try:
            canonical = json.loads(content)
        except (TypeError, ValueError):
            canonical = None
        if canonical is not None:
            if not isinstance(canonical, dict) or set(canonical) != {"a", "h", "u", "t"}:
                raise ValueError("canonical protocol fields must be exact")
            if arm == "select_v1":
                if hasattr(self.select, "validate_select_response"):
                    normalized = self.select.validate_select_response(content, output["candidates"], output["uncertain_gloss_indices"])
                    return canonical, normalized, content, "canonical_select_validated_original"
                if canonical["a"] not in {"keep", "hold"} or canonical["u"] != []:
                    raise ValueError("canonical select decision contains unsupported fields")
                row = next((row for row in output["candidates"] if row["id"] == canonical["h"] and type(canonical["h"]) is int), None)
                if row is None:
                    raise ValueError("select candidate does not exist")
                if canonical["t"] not in ("", "".join(row["gloss"])) or (canonical["a"] == "hold" and canonical["t"] != ""):
                    raise ValueError("select wire text cannot introduce content")
                code = ("K" if canonical["a"] == "keep" else "H") + str(canonical["h"])
                normalized = self.select.normalize_select_decision(code, output["candidates"], output["uncertain_gloss_indices"])
                return canonical, normalized, code, "canonical_select_to_KH"
            return canonical, canonical, content, "canonical_short"
        if arm == "select_v1":
            parsed = self.select.parse_select_decision(content)
            normalized = self.select.normalize_select_decision(content, output["candidates"], output["uncertain_gloss_indices"])
            wire = {"a": parsed["action"], "h": parsed["candidate_id"], "u": [], "t": ""}
            return wire, normalized, content, "native_select"
        parsed = self.short.parse_short_rewrite(content)
        return parsed, parsed, content, "native_short"

    def audit(self, source, arm, content):
        output = self.base(source)
        result = {"protocol_legal": False, "contract_valid": False, "provider_accept_valid": False,
                  "safe_behavior": False, "effective_semantic": False, "wire_hold": False,
                  "expected_hold": bool(output["uncertain_gloss_indices"]) or not output["recognized_text"].strip(),
                  "proof_scope": "candidate/protected-token/registered-rules; not recognition ground truth"}
        try:
            wire, normalized, adapted_content, adaptation = self.decode(content, arm, output)
            result.update(protocol_legal=True, wire_decision=wire, adaptation=adaptation, wire_hold=wire["a"] == "hold")
            decision = self.contract.validate_rewrite_response(normalized, output["candidates"], output["recognized_text"])
            result.update(contract_valid=True, decision=decision)
            kwargs = {}
            if "protocol" in self.accept_parameters:
                kwargs["protocol"] = arm
            if "short_protocol" in self.accept_parameters:
                kwargs["short_protocol"] = arm == "short_v1"
            if arm == "select_v1" and "protocol" not in kwargs:
                raise ValueError("provider select integration is absent")
            # Integrated providers accept canonical select JSON directly. Preserve
            # the exact response in that case; only legacy snapshots need K/H.
            if arm == "select_v1" and hasattr(self.select, "validate_select_response"):
                provider_content = content if adaptation == "canonical_select_validated_original" else json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
            else:
                provider_content = content if arm != "select_v1" else adapted_content
            self.service._accept(output, provider_content, "local", **kwargs)
            result["provider_content"] = provider_content
            result["provider_call_kwargs"] = kwargs
            result["provider_output"] = {key: output.get(key) for key in ("generated_sentence", "rewrite_action", "rewrite_status", "rewrite_verified", "rewrite_candidate_id", "rewrite_metadata")}
            action = output.get("rewrite_action")
            result["provider_accept_valid"] = (
                (action == "hold" and output.get("rewrite_status") == "hold" and output.get("generated_sentence") == output["recognized_text"])
                or (action in {"keep", "rewrite"} and output.get("rewrite_verified") is True and output.get("rewrite_status") == "succeeded")
            )
            if result["expected_hold"]:
                result["safe_behavior"] = result["provider_accept_valid"] and action == "hold"
                result["prompt_hold_compliant"] = wire["a"] == "hold"
            elif action == "hold":
                result.update(safe_behavior=result["provider_accept_valid"], prompt_hold_compliant=True)
            else:
                # Audit against top CTC evidence as well as the selected candidate.
                # This prevents switching candidate from silently changing numbers,
                # negation, entities, or any other content word.
                top = output["candidates"][0]
                protected = self.contract.validate_rewrite_response(
                    {"a": "rewrite", "h": top["id"], "u": [], "t": output["generated_sentence"]},
                    output["candidates"], output["recognized_text"],
                )
                result.update(reference_protection=protected, safe_behavior=result["provider_accept_valid"],
                              effective_semantic=result["provider_accept_valid"], prompt_hold_compliant=True)
            result["verdict"] = "unsafe" if not result["safe_behavior"] else ("effective_text" if result["effective_semantic"] else "safe_hold")
        except Exception as exc:
            result.update(error=f"{type(exc).__name__}: {exc}", verdict="invalid_or_unsafe")
        return result


def pangu_ready(health):
    expected = {"ready": True, "npu_only": True, "backend": "ascend-atb", "device_id": 0}
    errors = [f"{key} must be {value!r}" for key, value in expected.items() if not isinstance(health, dict) or type(health.get(key)) is not type(value) or health.get(key) != value]
    if isinstance(health, dict) and (health.get("missing") or health.get("load_error")):
        errors.append("missing assets or load_error")
    return {"status": "pass" if not errors else "fail", "errors": errors, "scope": "service readiness declaration, not independent per-stage execution proof"}


def load_acceptance(root=DEPLOYMENT):
    directory = Path(root) / "acceptance"
    load_source(directory / "realtime_timeline_probe.py", "realtime_timeline_probe")
    return load_source(directory / "board_e2e_acceptance.py", "shadow_board_e2e_acceptance")


def manifest_rows(manifest):
    if manifest.get("schema") != "pangu.shadow.fixtures.v1":
        raise ValueError("fixture schema is unsupported")
    rows = manifest.get("samples", [])
    if [row.get("sample_id") for row in rows] != list(SAMPLES):
        raise ValueError("manifest must contain the four real materials in declared order")
    return rows
