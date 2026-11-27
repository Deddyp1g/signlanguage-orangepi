"""Single-execute, descriptor-strict pyACL test; standard is reference only."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np

EXPECTED = {
    'inputs': [{'shape': [1,64,1296], 'dtype_code': 1, 'format_code': 2, 'bytes': 165888},
               {'shape': [1296,1024], 'dtype_code': 1, 'format_code': 2, 'bytes': 2654208}],
    'outputs': [{'shape': [1,64,1024], 'dtype_code': 1, 'format_code': 2, 'bytes': 131072}]}
OLD_CUSTOM = '67eef093abd549b4b5fc2795fc252c983de81c0bcfd16e798a4be2ee3d71a129'
OLD_ONE_NODE = '98c7a3379ec72dedf54b22c244c7e64165b19393d95eed71e1f1488438e96fb0'
FULL_STANDARD = '7141f4a24d518214f53c911f96a29b108539065867fe120931ca7d3914c01033'


def validate_descriptor(d):
    # ATC may expose the dense rank-2/3 IO as NCHW (0) rather than ND (2).
    # Only these unblocked layouts are allowed, and sizes must remain exact:
    # accepting a format enum alone must not admit padded or fractal storage.
    if set(d) != set(EXPECTED):
        raise ValueError(f'FrontV2 shape/dtype/format/byte contract mismatch: {d!r}')
    for direction, expected_entries in EXPECTED.items():
        entries = d[direction]
        if len(entries) != len(expected_entries):
            raise ValueError(f'FrontV2 shape/dtype/format/byte contract mismatch: {d!r}')
        for actual, expected in zip(entries, expected_entries):
            normalized = dict(actual)
            if normalized.get('format_code') not in (0, 2):
                raise ValueError(f'FrontV2 shape/dtype/format/byte contract mismatch: {d!r}')
            normalized['format_code'] = 2
            if normalized != expected:
                raise ValueError(f'FrontV2 shape/dtype/format/byte contract mismatch: {d!r}')


def classify_pair(custom, standard, left, right):
    available = (custom.get('result') == standard.get('result') == 'io_ok'
                 and left is not None and right is not None)
    numeric = bool(available and left.shape == right.shape == (1,64,1024)
                   and left.dtype == right.dtype == np.float16
                   and np.isfinite(left).all() and np.isfinite(right).all()
                   and np.any(left) and np.any(right)
                   and np.allclose(left, right, rtol=0.02, atol=0.002))
    return {'result': 'one_shot_numeric_match' if numeric else 'failed_or_incomplete',
            'numeric_match': numeric, 'rtol': 0.02, 'atol': 0.002,
            'max_abs_error': float(np.max(np.abs(left.astype(np.float32)-right.astype(np.float32)))) if available else None,
            'performance_proven': False, 'custom_pass_authoritative': False,
            'full_external_model_proven': False,
            'note': 'One-node one-shot only. No stable latency or full model acceptance.'}


def summarize_latency(samples):
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('at least two finite positive samples are required')
    return {
        'count': int(values.size),
        'p50_ms': float(np.percentile(values, 50)),
        'p95_ms': float(np.percentile(values, 95)),
        'min_ms': float(np.min(values)),
        'max_ms': float(np.max(values)),
    }


def compare_repeated_outputs(custom, standard, custom_outputs, standard_outputs,
                             custom_latency_ms, standard_latency_ms):
    custom_values = np.asarray(custom_outputs)
    standard_values = np.asarray(standard_outputs)
    custom_stats = summarize_latency(custom_latency_ms)
    standard_stats = summarize_latency(standard_latency_ms)
    valid = (
        custom.get('result') == standard.get('result') == 'io_ok'
        and custom_values.shape == standard_values.shape
        and custom_values.ndim == 4
        and custom_values.shape[1:] == (1, 64, 1024)
        and custom_values.dtype == standard_values.dtype == np.float16
        and custom_values.shape[0] == custom_stats['count'] == standard_stats['count']
        and np.isfinite(custom_values).all() and np.isfinite(standard_values).all()
        and np.all(np.any(custom_values.reshape(custom_values.shape[0], -1), axis=1))
        and np.all(np.any(standard_values.reshape(standard_values.shape[0], -1), axis=1))
    )
    numeric = bool(valid and np.allclose(custom_values, standard_values, rtol=0.02, atol=0.002))
    max_abs_error = (
        float(np.max(np.abs(custom_values.astype(np.float32) - standard_values.astype(np.float32))))
        if valid else None
    )
    speedup_p50 = standard_stats['p50_ms'] / custom_stats['p50_ms']
    return {
        'result': 'repeated_numeric_match' if numeric else 'failed_or_incomplete',
        'repeat': int(custom_stats['count']),
        'numeric_match': numeric,
        'rtol': 0.02,
        'atol': 0.002,
        'max_abs_error': max_abs_error,
        'custom': custom_stats,
        'standard': standard_stats,
        'speedup_p50': speedup_p50,
        'performance_measured': bool(valid),
        'performance_advantage_demonstrated': bool(numeric and speedup_p50 > 1.0),
        'performance_proven': bool(numeric and speedup_p50 > 1.0),
        'custom_pass_authoritative': False,
        'full_external_model_proven': False,
        'note': 'Repeated single-node ACL comparison only; excludes model load, other layers and service contention.',
    }


def compare_probe_evidence(evidence_dir):
    evidence_dir = Path(evidence_dir)
    reports = {
        role: json.loads((evidence_dir / f'{role}_probe.json').read_text(encoding='utf-8'))
        for role in ('custom', 'standard')
    }
    repeat = max(int(report.get('measured_execute_count', 1)) for report in reports.values())
    if repeat > 1:
        try:
            outputs = {
                role: np.load(evidence_dir / f'{role}_outputs.npy', allow_pickle=False)
                for role in ('custom', 'standard')
            }
            samples = {
                role: reports[role]['timing_samples_ms']['enqueue_sync']
                for role in ('custom', 'standard')
            }
            result = compare_repeated_outputs(
                reports['custom'], reports['standard'], outputs['custom'], outputs['standard'],
                samples['custom'], samples['standard'],
            )
            try:
                custom_total = summarize_latency(
                    reports['custom']['timing_samples_ms']['h2d_enqueue_sync_d2h']
                )
                standard_total = summarize_latency(
                    reports['standard']['timing_samples_ms']['h2d_enqueue_sync_d2h']
                )
                result['end_to_end_host_timing'] = {
                    'custom': custom_total,
                    'standard': standard_total,
                    'speedup_p50': standard_total['p50_ms'] / custom_total['p50_ms'],
                    'advantage_demonstrated': bool(
                        result['numeric_match']
                        and custom_total['p50_ms'] < standard_total['p50_ms']
                    ),
                    'scope': 'H2D + enqueue/synchronize + D2H host elapsed; excludes model load and other pipeline stages.',
                }
            except (KeyError, ValueError) as exc:
                result['end_to_end_host_timing'] = {
                    'available': False,
                    'note': f'End-to-end timing samples are incomplete: {exc}',
                }
            return result
        except (KeyError, OSError, ValueError) as exc:
            return {
                'result': 'failed_or_incomplete', 'repeat': repeat,
                'numeric_match': False, 'performance_proven': False,
                'custom_pass_authoritative': False, 'full_external_model_proven': False,
                'note': f'Repeated evidence is incomplete or invalid: {exc}',
            }

    def output(role):
        path = evidence_dir / f'{role}_output.npy'
        return np.load(path, allow_pickle=False) if path.exists() else None

    return classify_pair(
        reports['custom'], reports['standard'], output('custom'), output('standard')
    )


def execute(acl, model, checkpoint, repeat=1):
    report = {'result': 'running', 'pid': os.getpid(), 'lifecycle': [], 'enqueue_count': 0,
              'enqueue_rc': None, 'sync_rc': None, 'd2h_reached': False, 'cleanup_errors': [],
              'device_id': 0, 'reset_device_called': False, 'requested_repeat': repeat}
    initialized = False
    context = stream = model_id = desc = None
    datasets, buffers, pointers = [], [], []
    output = None
    outputs = []
    def event(name, code=None):
        report['lifecycle'].append({'stage': name, 'rc': code, 'monotonic_ns': time.monotonic_ns()})
        checkpoint(report)
    def check(name, value):
        code = value[-1] if isinstance(value, tuple) else value
        event(name, code)
        if code != 0:
            raise RuntimeError(f'{name}: return_code={code}')
        return value[0] if isinstance(value, tuple) else None
    try:
        check('acl.init', acl.init())
        initialized = True
        check('acl.rt.set_device', acl.rt.set_device(0))
        context = check('acl.rt.create_context', acl.rt.create_context(0))
        check('acl.rt.set_context', acl.rt.set_context(context))
        model_id = check('acl.mdl.load_from_file', acl.mdl.load_from_file(str(model)))
        desc = acl.mdl.create_desc()
        if desc is None:
            raise RuntimeError('null model descriptor')
        check('acl.mdl.get_desc', acl.mdl.get_desc(desc, model_id))
        descriptor = {}
        for direction in ['input', 'output']:
            count = int(getattr(acl.mdl, 'get_num_'+direction+'s')(desc))
            entries = []
            for i in range(count):
                dims = check('acl.mdl.get_'+direction+'_dims', getattr(acl.mdl, 'get_'+direction+'_dims')(desc, i))
                entries.append({'shape': list(dims['dims']),
                    'dtype_code': int(getattr(acl.mdl, 'get_'+direction+'_data_type')(desc,i)),
                    'format_code': int(getattr(acl.mdl, 'get_'+direction+'_format')(desc,i)),
                    'bytes': int(getattr(acl.mdl, 'get_'+direction+'_size_by_index')(desc,i))})
            descriptor[direction+'s'] = entries
        report['descriptor'] = descriptor
        validate_descriptor(descriptor)
        event('descriptor_verified')
        for direction in ['inputs','outputs']:
            dataset = acl.mdl.create_dataset()
            if dataset is None:
                raise RuntimeError('null dataset')
            datasets.append(dataset)
            for entry in descriptor[direction]:
                pointer = check('acl.rt.malloc', acl.rt.malloc(entry['bytes'],0))
                pointers.append(pointer)
                buffer = acl.create_data_buffer(pointer,entry['bytes'])
                if buffer is None:
                    raise RuntimeError('null data buffer')
                buffers.append(buffer)
                check('acl.mdl.add_dataset_buffer', acl.mdl.add_dataset_buffer(dataset,buffer))
        stream = check('acl.rt.create_stream',acl.rt.create_stream())
        rng = np.random.default_rng(20261013)
        inputs = [np.ascontiguousarray(rng.normal(0,0.02,e['shape']).astype(np.float16)) for e in EXPECTED['inputs']]
        if repeat == 1:
            started = time.perf_counter_ns()
            for pointer,value in zip(pointers,inputs):
                check('H2D',acl.rt.memcpy(pointer,value.nbytes,acl.util.numpy_to_ptr(value),value.nbytes,1))
            queued = time.perf_counter_ns()
            report['enqueue_count'] += 1
            report['enqueue_rc'] = acl.mdl.execute_async(model_id,datasets[0],datasets[1],stream)
            check('acl.mdl.execute_async',report['enqueue_rc'])
            report['sync_rc'] = acl.rt.synchronize_stream(stream)
            check('acl.rt.synchronize_stream',report['sync_rc'])
            completed = time.perf_counter_ns()
            output = np.empty((1,64,1024),dtype=np.float16)
            report['d2h_reached'] = True
            check('D2H',acl.rt.memcpy(acl.util.numpy_to_ptr(output),output.nbytes,pointers[-1],output.nbytes,2))
            finished = time.perf_counter_ns()
            report['timing_ms'] = {'enqueue_sync': (completed-queued)/1e6, 'h2d_enqueue_sync_d2h': (finished-started)/1e6}
            outputs = [output]
            report['measured_execute_count'] = 1
        else:
            def run_once():
                value = np.empty((1,64,1024), dtype=np.float16)
                started = time.perf_counter_ns()
                for pointer, source in zip(pointers, inputs):
                    code = acl.rt.memcpy(pointer, source.nbytes, acl.util.numpy_to_ptr(source), source.nbytes, 1)
                    if code != 0:
                        raise RuntimeError(f'H2D return_code={code}')
                queued = time.perf_counter_ns()
                code = acl.mdl.execute_async(model_id, datasets[0], datasets[1], stream)
                if code != 0:
                    raise RuntimeError(f'acl.mdl.execute_async return_code={code}')
                code = acl.rt.synchronize_stream(stream)
                if code != 0:
                    raise RuntimeError(f'acl.rt.synchronize_stream return_code={code}')
                completed = time.perf_counter_ns()
                code = acl.rt.memcpy(acl.util.numpy_to_ptr(value), value.nbytes, pointers[-1], value.nbytes, 2)
                if code != 0:
                    raise RuntimeError(f'D2H return_code={code}')
                finished = time.perf_counter_ns()
                return value, (completed-queued)/1e6, (finished-started)/1e6

            warmup, _, _ = run_once()
            if not np.isfinite(warmup).all() or not np.any(warmup):
                raise RuntimeError('warmup produced non-finite or all-zero output')
            event('repeat_warmup_complete')
            kernel_samples, total_samples = [], []
            for index in range(repeat):
                value, kernel_ms, total_ms = run_once()
                outputs.append(value)
                kernel_samples.append(kernel_ms)
                total_samples.append(total_ms)
                report['measured_execute_count'] = len(outputs)
                event(f'measured_execute_{index + 1}')
            output = outputs[-1]
            report['enqueue_count'] = repeat + 1
            report['measured_execute_count'] = repeat
            report['enqueue_rc'] = 0
            report['sync_rc'] = 0
            report['d2h_reached'] = True
            report['timing_samples_ms'] = {'enqueue_sync': kernel_samples,
                                           'h2d_enqueue_sync_d2h': total_samples}
            report['timing_ms'] = {'enqueue_sync': float(np.median(kernel_samples)),
                                   'h2d_enqueue_sync_d2h': float(np.median(total_samples))}
        report['output_finite'] = bool(all(np.isfinite(value).all() for value in outputs))
        report['output_nonzero'] = bool(all(np.any(value) for value in outputs))
        if not report['output_finite'] or not report['output_nonzero']:
            raise RuntimeError('non-finite or all-zero output; noop is not a pass')
        report['result'] = 'io_ok'
    except Exception as exc:
        report['result'] = 'failed'
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
        event('failure')
    finally:
        def cleanup(name, method, arg=None):
            try:
                value = method() if arg is None else method(arg)
                code = value[-1] if isinstance(value,tuple) else value
                event(name,code)
                if code != 0:
                    report['cleanup_errors'].append(f'{name}: {code}')
                return code == 0
            except Exception as exc:
                report['cleanup_errors'].append(f'{name}: {exc}')
                return False
        # Stop/retire this process's stream and model before freeing its memory.
        # On teardown failure leave device allocations to context/process cleanup.
        stream_ok = stream is None or cleanup('destroy_stream',acl.rt.destroy_stream,stream)
        model_ok = model_id is None or cleanup('unload',acl.mdl.unload,model_id)
        if stream_ok and model_ok:
            for buffer in buffers:
                cleanup('destroy_data_buffer',acl.destroy_data_buffer,buffer)
            for dataset in datasets:
                cleanup('destroy_dataset',acl.mdl.destroy_dataset,dataset)
            for pointer in pointers:
                cleanup('free',acl.rt.free,pointer)
        else:
            report['cleanup_errors'].append('buffer_free_skipped: stream/model not retired')
        if desc is not None:
            cleanup('destroy_desc',acl.mdl.destroy_desc,desc)
        if context is not None:
            cleanup('destroy_context',acl.rt.destroy_context,context)
        if initialized:
            cleanup('finalize',acl.finalize)
        if report['cleanup_errors'] and report['result'] == 'io_ok':
            report['result'] = 'failed_cleanup'
        event('finished')
    return report, output, outputs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--iso',type=Path,required=True)
    parser.add_argument('--role',choices=['custom','standard','compare'],required=True)
    parser.add_argument('--repeat',type=int,default=1,
                        help='measured serial NPU executions after one warmup; use 100 for stability comparison')
    parser.add_argument('--controller-owns-npu-slot',action='store_true')
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error('--repeat must be at least 1')
    iso = args.iso.resolve()
    if args.role == 'compare':
        evidence = iso / 'evidence'
        report = compare_probe_evidence(evidence)
        comparison_name = 'repeated_comparison.json' if report.get('repeat', 1) > 1 else 'one_shot_comparison.json'
        (evidence/comparison_name).write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
        print(json.dumps(report,indent=2))
        return 0 if report['numeric_match'] else 1
    if not args.controller_owns_npu_slot:
        parser.error('controller NPU slot acknowledgement required; no ACL imported')
    target = iso/f'evidence/{args.role}_probe.json'
    if target.exists():
        parser.error('prior attempt exists; refusing repeat')
    receipt = json.loads((iso/'evidence/build_receipt.json').read_text())
    model = iso/f'om/{args.role}.om'
    dig = hashlib.sha256(model.read_bytes()).hexdigest()
    expected_role = 'custom_candidate' if args.role == 'custom' else 'standard_reference'
    if receipt[args.role]['role'] != expected_role or receipt[args.role]['sha256'] != dig:
        parser.error('role/hash mismatch')
    if dig in [OLD_CUSTOM,OLD_ONE_NODE,FULL_STANDARD] or receipt['custom']['sha256'] == receipt['standard']['sha256']:
        parser.error('old experiment/full standard/hash collision refused')
    if hashlib.sha256((iso/'package.json').read_bytes()).hexdigest() != receipt['package_sha256']:
        parser.error('package binding changed')
    def checkpoint(report):
        report['role'] = expected_role
        report['model_sha256'] = dig
        target.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'stage':report['lifecycle'][-1], 'result':report['result']}),flush=True)
    import acl
    report,output,outputs = execute(acl,model,checkpoint,repeat=args.repeat)
    if output is not None and report['result'] == 'io_ok':
        np.save(iso/f'evidence/{args.role}_output.npy',output,allow_pickle=False)
        if len(outputs) > 1:
            np.save(iso/f'evidence/{args.role}_outputs.npy',np.stack(outputs),allow_pickle=False)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report['result'] == 'io_ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
