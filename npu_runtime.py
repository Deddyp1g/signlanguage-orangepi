#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Small, defensive wrappers for Ascend OM inference backends."""

from __future__ import annotations

import os
from pathlib import Path
import threading

import numpy as np
from device_policy import DevicePolicyError


def _dtype(value):
    if value is None:
        return None
    try:
        return np.dtype(value)
    except (TypeError, ValueError):
        return None


def _shape(value):
    try:
        return tuple(int(x) for x in value)
    except (TypeError, ValueError):
        return None


def _normalize_io(value):
    """Return a metadata list while tolerating ais-bench tuple wrappers."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


class AscendOmSession:
    def __init__(self, model_path: str | Path, device_id: int = 0):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"missing OM model: {self.model_path}")
        self._lock = threading.Lock()
        self._closed = False
        self._successful_calls = 0
        self._last_error = None
        self._self_test = {"passed": False}
        self._input_shapes = []
        self._output_shapes = []
        self._input_dtypes = []
        self._output_dtypes = []
        # Keep the singular attributes as a compatibility view for the
        # existing one-input application models.
        self._input_shape = None
        self._output_shape = None
        self._input_dtype = None
        self._output_dtype = None
        self._acl_session = None
        self._session = None
        backend = os.environ.get("NPU_RUNTIME_BACKEND", "auto").lower()
        if backend != "ais":
            try:
                self._acl_session = PyAclOmSession(self.model_path, device_id=device_id)
            except ImportError:
                if backend == "acl":
                    raise
            else:
                self._input_shapes = list(self._acl_session.input_shapes)
                self._output_shapes = list(self._acl_session.output_shapes)
                self._input_dtypes = list(self._acl_session.input_dtypes)
                self._output_dtypes = list(self._acl_session.output_dtypes)
                self._input_shape = self._input_shapes[0]
                self._output_shape = self._output_shapes[0]
                self._input_dtype = self._input_dtypes[0]
                self._output_dtype = self._output_dtypes[0]
                return
        try:
            from ais_bench.infer.interface import InferSession
        except ImportError:
            self._session = None
            self._acl_session = PyAclOmSession(self.model_path, device_id=device_id)
            self._input_shapes = list(self._acl_session.input_shapes)
            self._output_shapes = list(self._acl_session.output_shapes)
            self._input_dtypes = list(self._acl_session.input_dtypes)
            self._output_dtypes = list(self._acl_session.output_dtypes)
            self._input_shape = self._input_shapes[0]
            self._output_shape = self._output_shapes[0]
            self._input_dtype = self._input_dtypes[0]
            self._output_dtype = self._output_dtypes[0]
        else:
            self._session = InferSession(device_id, str(self.model_path))
            inputs = _normalize_io(self._session.get_inputs())
            outputs = _normalize_io(self._session.get_outputs())
            if not inputs or not outputs:
                raise RuntimeError(f"OM model has no input/output: {self.model_path}")
            input_shapes = [_shape(getattr(item, "shape", None)) for item in inputs]
            output_shapes = [_shape(getattr(item, "shape", None)) for item in outputs]
            input_dtypes = [_dtype(getattr(item, "datatype", None)) for item in inputs]
            output_dtypes = [_dtype(getattr(item, "datatype", None)) for item in outputs]
            if any(dtype is None for dtype in input_dtypes + output_dtypes):
                free_resource = getattr(self._session, "free_resource", None)
                if callable(free_resource):
                    free_resource()
                self._session = None
                self._acl_session = PyAclOmSession(self.model_path, device_id=device_id)
                self._input_shapes = list(self._acl_session.input_shapes)
                self._output_shapes = list(self._acl_session.output_shapes)
                self._input_dtypes = list(self._acl_session.input_dtypes)
                self._output_dtypes = list(self._acl_session.output_dtypes)
            else:
                self._input_shapes = input_shapes
                self._output_shapes = output_shapes
                self._input_dtypes = input_dtypes
                self._output_dtypes = output_dtypes
            self._input_shape = self._input_shapes[0]
            self._output_shape = self._output_shapes[0]
            self._input_dtype = self._input_dtypes[0]
            self._output_dtype = self._output_dtypes[0]

    @property
    def input_shapes(self):
        return tuple(self._input_shapes)

    @property
    def output_shapes(self):
        return tuple(self._output_shapes)

    def _normalize_inputs(self, input_value):
        if isinstance(input_value, np.ndarray):
            values = [input_value]
        elif isinstance(input_value, (list, tuple)):
            values = list(input_value)
        else:
            raise TypeError("input must be a numpy.ndarray or a sequence of numpy.ndarray")
        if len(values) != len(self._input_shapes):
            raise ValueError(
                f"input count mismatch: got {len(values)}, expected {len(self._input_shapes)}"
            )
        for index, (array, shape, dtype) in enumerate(zip(values, self._input_shapes, self._input_dtypes)):
            if not isinstance(array, np.ndarray):
                raise TypeError(f"input[{index}] must be a numpy.ndarray")
            if dtype is not None and array.dtype != dtype:
                raise TypeError(f"input[{index}] dtype mismatch: got {array.dtype}, expected {dtype}")
            if shape is not None and tuple(array.shape) != shape:
                raise ValueError(f"input[{index}] shape mismatch: got {array.shape}, expected {shape}")
            if not array.flags.c_contiguous:
                raise ValueError(f"input[{index}] must be C-contiguous")
        return values

    def infer(self, input_array: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...]):
        with self._lock:
            if self._closed:
                raise RuntimeError("OM session is closed")
            inputs = self._normalize_inputs(input_array)
            try:
                if self._acl_session is not None:
                    output = self._acl_session.infer(inputs)
                else:
                    outputs = self._session.infer(inputs)
                    if not outputs:
                        raise RuntimeError(f"OM model returned no outputs: {self.model_path}")
                    output = [np.asarray(value) for value in _normalize_io(outputs)]
                output_values = _normalize_io(output)
                if len(output_values) != len(self._output_shapes):
                    raise ValueError(
                        f"output count mismatch: got {len(output_values)}, expected {len(self._output_shapes)}"
                    )
                for index, (value, shape, dtype) in enumerate(
                    zip(output_values, self._output_shapes, self._output_dtypes)
                ):
                    value = np.asarray(value)
                    if shape is not None and tuple(value.shape) != shape:
                        raise ValueError(f"output[{index}] shape mismatch: got {value.shape}, expected {shape}")
                    if dtype is not None and value.dtype != dtype:
                        raise TypeError(f"output[{index}] dtype mismatch: got {value.dtype}, expected {dtype}")
                    output_values[index] = value
                self._successful_calls += 1
                self._self_test = {"passed": True}
                return output_values[0] if len(output_values) == 1 else output_values
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def warmup(self):
        if not self._input_shapes or any(shape is None for shape in self._input_shapes):
            raise RuntimeError("OM input shape is unavailable")
        values = [np.zeros(shape, dtype=dtype or np.float32)
                  for shape, dtype in zip(self._input_shapes, self._input_dtypes)]
        self.infer(values if len(values) > 1 else values[0])
        return self.status()

    def status(self):
        return {"ready": not self._closed and self._successful_calls > 0 and self._last_error is None,
                "successful_calls": self._successful_calls, "self_test": dict(self._self_test),
                "last_error": self._last_error, "closed": self._closed}

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._acl_session is not None:
                self._acl_session.close()
            elif self._session is not None:
                free_resource = getattr(self._session, "free_resource", None)
                if callable(free_resource):
                    free_resource()


class PyAclOmSession:
    """Multi-input/multi-output pyACL runner with process-wide ownership."""

    _ACL_MEM_MALLOC_HUGE_FIRST = 0
    _ACL_MEMCPY_HOST_TO_DEVICE = 1
    _ACL_MEMCPY_DEVICE_TO_HOST = 2
    _initialized = False
    _context = None
    _device_id = None
    _references = 0
    _init_lock = threading.Lock()
    _runtime_lock = threading.Lock()

    def __init__(self, model_path: str | Path, device_id: int = 0):
        try:
            import acl
        except ImportError as exc:
            raise ImportError("pyACL is not available; source the CANN environment first") from exc
        self.acl = acl
        self.model_path = Path(model_path)
        self.device_id = device_id
        self.context = self.model_id = self.model_desc = None
        self.input_size = self.output_size = None
        self.input_shape = self.output_shape = None
        self.input_dtype = self.output_dtype = None
        self.input_sizes = []
        self.output_sizes = []
        self.input_shapes = []
        self.output_shapes = []
        self.input_dtypes = []
        self.output_dtypes = []
        self.input_devs = []
        self.output_devs = []
        self.input_dataset = self.output_dataset = None
        self.input_buffers = []
        self.output_buffers = []
        self._closed = False
        self._registered = False
        initialized_here = False
        try:
            with self._init_lock:
                if not self.__class__._initialized:
                    self._check_ret("acl.init", acl.init())
                    self._check_ret("acl.rt.set_device", acl.rt.set_device(device_id))
                    context, ret = acl.rt.create_context(device_id)
                    self._check_ret("acl.rt.create_context", ret)
                    self.__class__._context = context
                    self.__class__._device_id = device_id
                    self.__class__._initialized = True
                    initialized_here = True
                elif self.__class__._device_id != device_id:
                    raise RuntimeError(f"pyACL already initialized on device {self.__class__._device_id}")
                self.context = self.__class__._context
                self.model_id, ret = acl.mdl.load_from_file(str(self.model_path))
                self._check_ret("acl.mdl.load_from_file", ret)
                self.model_desc = acl.mdl.create_desc()
                self._check_ret("acl.mdl.get_desc", acl.mdl.get_desc(self.model_desc, self.model_id))
                input_count = self._count("get_num_inputs", 1)
                output_count = self._count("get_num_outputs", 1)
                self.input_sizes = [
                    int(acl.mdl.get_input_size_by_index(self.model_desc, index))
                    for index in range(input_count)
                ]
                self.output_sizes = [
                    int(acl.mdl.get_output_size_by_index(self.model_desc, index))
                    for index in range(output_count)
                ]
                self.input_shapes = [
                    self._dims("get_input_dims", (1, size // 4), index)
                    for index, size in enumerate(self.input_sizes)
                ]
                self.output_shapes = [
                    self._dims("get_output_dims", (1, size // 4), index)
                    for index, size in enumerate(self.output_sizes)
                ]
                self.input_dtypes = [self._dtype_for_size(size, shape)
                                     for size, shape in zip(self.input_sizes, self.input_shapes)]
                self.output_dtypes = [self._dtype_for_size(size, shape)
                                      for size, shape in zip(self.output_sizes, self.output_shapes)]
                self.input_shape = self.input_shapes[0]
                self.output_shape = self.output_shapes[0]
                self.input_dtype = self.input_dtypes[0]
                self.output_dtype = self.output_dtypes[0]
                self.input_size = self.input_sizes[0]
                self.output_size = self.output_sizes[0]
                self._create_io_buffers()
                self.__class__._references += 1
                self._registered = True
        except Exception:
            self._close_handles()
            if initialized_here:
                self.__class__.finalize_runtime(acl)
            raise

    def _count(self, method, fallback):
        fn = getattr(self.acl.mdl, method, None)
        if fn is None:
            return fallback
        value = fn(self.model_desc)
        if isinstance(value, tuple):
            value = value[0]
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return fallback

    def _dims(self, method, fallback, index):
        fn = getattr(self.acl.mdl, method, None)
        if fn is None:
            return tuple(fallback)
        try:
            value = fn(self.model_desc, index)
        except TypeError:
            value = fn(self.model_desc)
        if isinstance(value, tuple):
            value = value[0]
        if isinstance(value, dict):
            value = value.get("dims")
        shape = _shape(value)
        return shape or tuple(fallback)

    @staticmethod
    def _dtype_for_size(size, shape):
        elements = int(np.prod(shape)) if shape else 0
        if elements and size == elements * np.dtype(np.float16).itemsize:
            return np.dtype(np.float16)
        if elements and size == elements * np.dtype(np.float32).itemsize:
            return np.dtype(np.float32)
        if elements and size == elements * np.dtype(np.int32).itemsize:
            return np.dtype(np.int32)
        return np.dtype(np.uint8)

    def _normalize_inputs(self, input_value):
        values = [input_value] if isinstance(input_value, np.ndarray) else list(input_value)
        if len(values) != len(self.input_shapes):
            raise ValueError(f"input count mismatch: got {len(values)}, expected {len(self.input_shapes)}")
        for index, (value, shape, dtype) in enumerate(
            zip(values, self.input_shapes, self.input_dtypes)
        ):
            if not isinstance(value, np.ndarray):
                raise TypeError(f"input[{index}] must be a numpy.ndarray")
            if tuple(value.shape) != tuple(shape):
                raise ValueError(f"input[{index}] shape mismatch: got {value.shape}, expected {shape}")
            if value.dtype != dtype:
                raise TypeError(f"input[{index}] dtype mismatch: got {value.dtype}, expected {dtype}")
            if not value.flags.c_contiguous:
                raise ValueError(f"input[{index}] must be C-contiguous")
        return values

    def infer(self, input_array: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...]):
        if self._closed:
            raise RuntimeError("OM session is closed")
        inputs = self._normalize_inputs(input_array)
        acl = self.acl
        with self._runtime_lock:
            self._check_ret("acl.rt.set_context", acl.rt.set_context(self.context))
            for index, value in enumerate(inputs):
                ret = acl.rt.memcpy(
                    self.input_devs[index], self.input_sizes[index],
                    acl.util.numpy_to_ptr(value), value.nbytes,
                    self._ACL_MEMCPY_HOST_TO_DEVICE,
                )
                self._check_ret(f"acl.rt.memcpy(H2D input[{index}])", ret)
            self._check_ret("acl.mdl.execute", acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset))
            outputs = []
            for index, (size, shape, dtype) in enumerate(
                zip(self.output_sizes, self.output_shapes, self.output_dtypes)
            ):
                output = np.empty(int(np.prod(shape)), dtype=dtype)
                ret = acl.rt.memcpy(
                    acl.util.numpy_to_ptr(output), output.nbytes,
                    self.output_devs[index], size,
                    self._ACL_MEMCPY_DEVICE_TO_HOST,
                )
                self._check_ret(f"acl.rt.memcpy(D2H output[{index}])", ret)
                outputs.append(output.reshape(shape))
            return outputs[0] if len(outputs) == 1 else outputs

    def _create_io_buffers(self):
        acl = self.acl
        self.input_dataset, self.output_dataset = acl.mdl.create_dataset(), acl.mdl.create_dataset()
        for index, size in enumerate(self.input_sizes):
            dev, ret = acl.rt.malloc(size, self._ACL_MEM_MALLOC_HUGE_FIRST)
            self._check_ret(f"acl.rt.malloc(input[{index}])", ret)
            buffer = acl.create_data_buffer(dev, size)
            self.input_devs.append(dev)
            self.input_buffers.append(buffer)
            self._check_ret(
                f"acl.mdl.add_dataset_buffer(input[{index}])",
                acl.mdl.add_dataset_buffer(self.input_dataset, buffer),
            )
        for index, size in enumerate(self.output_sizes):
            dev, ret = acl.rt.malloc(size, self._ACL_MEM_MALLOC_HUGE_FIRST)
            self._check_ret(f"acl.rt.malloc(output[{index}])", ret)
            buffer = acl.create_data_buffer(dev, size)
            self.output_devs.append(dev)
            self.output_buffers.append(buffer)
            self._check_ret(
                f"acl.mdl.add_dataset_buffer(output[{index}])",
                acl.mdl.add_dataset_buffer(self.output_dataset, buffer),
            )

    def _close_handles(self):
        acl = self.acl
        for buffer in self.input_buffers + self.output_buffers:
            if buffer is not None:
                acl.destroy_data_buffer(buffer)
        for dataset in (self.input_dataset, self.output_dataset):
            if dataset is not None:
                acl.mdl.destroy_dataset(dataset)
        for dev in self.input_devs + self.output_devs:
            if dev is not None:
                acl.rt.free(dev)
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
        if self.model_desc is not None:
            acl.mdl.destroy_desc(self.model_desc)
        self.input_buffers.clear(); self.output_buffers.clear()
        self.input_devs.clear(); self.output_devs.clear()
        self.input_dataset = self.output_dataset = None
        self.model_id = self.model_desc = None

    def close(self):
        with self._init_lock:
            if self._closed:
                return
            self._closed = True
            self._close_handles()
            if self._registered:
                self.__class__._references = max(0, self.__class__._references - 1)
                self._registered = False
            self.context = None

    @classmethod
    def finalize_runtime(cls, acl_module=None):
        acl = acl_module
        if acl is None:
            try: import acl
            except ImportError: return
        if cls._context is not None:
            acl.rt.destroy_context(cls._context); cls._context = None
        if cls._initialized:
            acl.finalize(); cls._initialized = False
        cls._device_id = None; cls._references = 0

    @staticmethod
    def _check_ret(name, ret):
        if isinstance(ret, tuple): ret = ret[-1]
        if ret not in (0, None): raise RuntimeError(f"{name} failed: {ret}")


def try_create_om_session(model_path: str | Path | None, device_id: int = 0) -> AscendOmSession:
    """创建 OM 会话；缺失或异常时始终失败，不提供 CPU fallback。"""

    if not model_path:
        raise DevicePolicyError({
            "status": "unsupported_npu_runtime",
            "reason": "未配置 OM 模型路径；NPU 部署拒绝回退到 CPU。",
            "source": "npu_runtime",
        })
    path = Path(model_path)
    if not path.exists():
        raise DevicePolicyError({
            "status": "unsupported_npu_runtime",
            "reason": f"OM 模型不存在：{path}；NPU 部署拒绝回退到 CPU。",
            "source": "npu_runtime",
        })
    try:
        return AscendOmSession(path, device_id=device_id)
    except Exception as exc:
        raise DevicePolicyError({
            "status": "unsupported_npu_runtime",
            "reason": f"OM 后端不可用：{exc}；NPU 部署拒绝回退到 CPU。",
            "source": "npu_runtime",
        }) from exc
