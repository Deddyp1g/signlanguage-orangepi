"""Hardware/weight boundaries for model regression tests; no real NPU calls."""
import threading
import time
from types import SimpleNamespace

import numpy as np


class FakeAIS:
    instances = []
    output = np.zeros((1, 7), np.float32)

    def __init__(self, device, path):
        self.freed = False
        self.active = 0
        self.max_active = 0
        self.fail = False
        self.instances.append(self)

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 2, 2], datatype=np.float32)]

    def get_outputs(self):
        return [SimpleNamespace(name="logits", shape=[1, 7], datatype=np.float32)]

    def infer(self, inputs):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.005)
            if self.fail:
                raise RuntimeError("injected execution failure")
            return [self.output.copy()]
        finally:
            self.active -= 1

    def free_resource(self):
        self.freed = True


def ais_modules():
    return {"ais_bench": SimpleNamespace(), "ais_bench.infer": SimpleNamespace(),
            "ais_bench.infer.interface": SimpleNamespace(InferSession=FakeAIS)}


class FakeACL:
    """Models the pyACL handle ownership API, including partial allocation failure."""
    def __init__(self, fail_at=None, input_shape=(1, 3, 2, 2), output_shape=(2, 3)):
        self.fail_at = fail_at
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.live = {}
        self.events = []
        self.serial = 0
        self.init_calls = 0
        self.finalize_calls = 0
        self.reset_calls = 0
        self.rt = SimpleNamespace(
            set_device=lambda device: self.ret("set_device"),
            create_context=lambda device: (self.new("context"), 0),
            set_context=lambda context: self.ret("set_context"),
            destroy_context=self.drop, reset_device=self.reset_device,
            malloc=self.malloc, free=self.drop, memcpy=self.memcpy)
        self.mdl = SimpleNamespace(
            load_from_file=lambda path: (self.new("model"), 0), unload=self.drop,
            create_desc=lambda: self.new("desc"), destroy_desc=self.drop,
            get_desc=lambda *args: self.ret("get_desc"),
            get_num_inputs=lambda desc: 1, get_num_outputs=lambda desc: 1,
            get_input_dims=lambda *args: ({"name": "images", "dims": list(input_shape)}, 0),
            get_output_dims=lambda *args: ({"name": "features", "dims": list(output_shape)}, 0),
            get_input_data_type=lambda *args: 0, get_output_data_type=lambda *args: 0,
            get_input_size_by_index=lambda *args: int(np.prod(input_shape)) * 4,
            get_output_size_by_index=lambda *args: int(np.prod(output_shape)) * 4,
            create_dataset=lambda: self.new("dataset"), destroy_dataset=self.drop,
            add_dataset_buffer=lambda dataset, buf: (dataset, self.ret("add_buffer")),
            execute=lambda *args: self.ret("execute"))
        self.util = SimpleNamespace(numpy_to_ptr=lambda arr: arr)

    def ret(self, event):
        self.events.append(event)
        return 7 if self.fail_at == event else 0

    def new(self, kind):
        self.serial += 1
        self.live[self.serial] = kind
        return self.serial

    def drop(self, handle):
        self.events.append("drop_" + self.live.pop(handle))
        return 0

    def init(self):
        self.init_calls += 1
        time.sleep(0.005)
        return 0

    def finalize(self):
        self.finalize_calls += 1
        return 0

    def reset_device(self, device):
        self.reset_calls += 1
        return 0

    def malloc(self, size, flag):
        if self.fail_at == "malloc" and "memory" in self.live.values():
            return None, 7
        return self.new("memory"), 0

    def memcpy(self, dst, dst_size, src, size, kind):
        if isinstance(dst, np.ndarray):
            dst.fill(0)
        return self.ret("memcpy")

    def create_data_buffer(self, ptr, size):
        return self.new("buffer")

    destroy_data_buffer = drop


class FakeOM:
    def __init__(self, output, input_shape):
        self.output = np.asarray(output, dtype=np.float32)
        self.input_shape = tuple(input_shape)
        self.output_shape = self.output.shape
        self.input_dtype = self.output_dtype = np.dtype("float32")
        self.calls = 0
        self.closed = False
        self.fail = False

    def infer(self, array):
        if self.fail:
            raise RuntimeError("injected execution failure")
        self.calls += 1
        return self.output.copy()

    def status(self):
        return {"backend": "test", "ready": self.calls > 0 and not self.closed,
                "successful_calls": self.calls, "closed": self.closed}

    def warmup(self):
        self.infer(np.zeros(self.input_shape, np.float32))
        return self.status()

    def close(self):
        self.closed = True
