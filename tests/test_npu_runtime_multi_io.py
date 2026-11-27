import sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class MultiInputAIS:
    def __init__(self, device, path):
        self.calls = []

    def get_inputs(self):
        return [
            SimpleNamespace(shape=[1, 512, 64], datatype=np.float16),
            SimpleNamespace(shape=[1024, 257, 5], datatype=np.float16),
            SimpleNamespace(shape=[1024], datatype=np.float16),
            SimpleNamespace(shape=[1024, 1024, 5], datatype=np.float16),
            SimpleNamespace(shape=[1024], datatype=np.float16),
        ]

    def get_outputs(self):
        return [SimpleNamespace(shape=[1, 1024, 13], datatype=np.float16)]

    def infer(self, inputs):
        self.calls.append(inputs)
        assert len(inputs) == 5
        return [np.zeros((1, 1024, 13), dtype=np.float16)]

    def free_resource(self):
        pass


def test_ais_session_accepts_custom_op_five_fp16_inputs(tmp_path):
    import npu_runtime

    model = tmp_path / "custom.om"
    model.touch()
    modules = {
        "ais_bench": SimpleNamespace(),
        "ais_bench.infer": SimpleNamespace(),
        "ais_bench.infer.interface": SimpleNamespace(InferSession=MultiInputAIS),
    }
    inputs = [
        np.zeros((1, 512, 64), dtype=np.float16),
        np.zeros((1024, 257, 5), dtype=np.float16),
        np.zeros((1024,), dtype=np.float16),
        np.zeros((1024, 1024, 5), dtype=np.float16),
        np.zeros((1024,), dtype=np.float16),
    ]
    with patch.dict(sys.modules, modules):
        session = npu_runtime.AscendOmSession(model)
        try:
            output = session.infer(inputs)
        finally:
            session.close()
    assert output.shape == (1, 1024, 13)
    assert output.dtype == np.float16


def test_ais_session_rejects_wrong_custom_op_input_count(tmp_path):
    import npu_runtime

    model = tmp_path / "custom.om"
    model.touch()
    modules = {
        "ais_bench": SimpleNamespace(),
        "ais_bench.infer": SimpleNamespace(),
        "ais_bench.infer.interface": SimpleNamespace(InferSession=MultiInputAIS),
    }
    with patch.dict(sys.modules, modules):
        session = npu_runtime.AscendOmSession(model)
        try:
            with pytest.raises(ValueError, match="input count"):
                session.infer([np.zeros((1, 512, 64), dtype=np.float16)])
        finally:
            session.close()


def test_ais_missing_dtype_metadata_falls_back_to_acl(tmp_path):
    import npu_runtime

    class MissingDtypeAIS(MultiInputAIS):
        def get_inputs(self):
            return [SimpleNamespace(shape=item.shape, datatype=None) for item in super().get_inputs()]

        def get_outputs(self):
            return [SimpleNamespace(shape=[1, 1024, 13], datatype=None)]

    class FakeAclSession:
        input_shapes = tuple(tuple(item.shape) for item in MissingDtypeAIS(None, None).get_inputs())
        output_shapes = ((1, 1024, 13),)
        input_dtypes = [np.dtype("float16")] * 5
        output_dtypes = [np.dtype("float16")]

        def __init__(self, *args, **kwargs):
            pass

        def infer(self, inputs):
            return np.zeros((1, 1024, 13), dtype=np.float16)

        def close(self):
            pass

    model = tmp_path / "custom.om"
    model.touch()
    modules = {
        "ais_bench": SimpleNamespace(),
        "ais_bench.infer": SimpleNamespace(),
        "ais_bench.infer.interface": SimpleNamespace(InferSession=MissingDtypeAIS),
    }
    inputs = [
        np.zeros(shape, dtype=np.float16)
        for shape in FakeAclSession.input_shapes
    ]
    with patch.dict(sys.modules, modules), patch.object(npu_runtime, "PyAclOmSession", FakeAclSession):
        session = npu_runtime.AscendOmSession(model)
        try:
            output = session.infer(inputs)
            assert session._acl_session is not None
        finally:
            session.close()
    assert output.dtype == np.float16


def test_ais_session_close_tolerates_missing_free_resource(tmp_path):
    import npu_runtime

    class NoFreeAIS(MultiInputAIS):
        def __init__(self, device, path):
            pass

    model = tmp_path / "custom.om"
    model.touch()
    modules = {
        "ais_bench": SimpleNamespace(),
        "ais_bench.infer": SimpleNamespace(),
        "ais_bench.infer.interface": SimpleNamespace(InferSession=NoFreeAIS),
    }
    with patch.dict(sys.modules, modules):
        session = npu_runtime.AscendOmSession(model)
        session.close()
