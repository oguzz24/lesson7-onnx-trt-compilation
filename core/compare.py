from argparse import ArgumentParser
import csv
import importlib
import json
from pathlib import Path
import platform
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from core.model import load_resnet18
from core.utils import measure_inference


SIZES = (224, 256, 384, 512)
BACKENDS = ('PyTorch', 'ONNX Runtime', 'Torch-TensorRT')
COLUMNS = ('Движок', 'Устройство', 'Точность', 'Сторона, пикс.', 'Батч',
           'мс/батч', 'мс/изображение', 'FPS', 'Ст. откл., мс', 'Ускорение')
RESULTS = Path('results')


def load_optional(name):
    try:
        return importlib.import_module(name), None
    except Exception as error:
        return None, f'{type(error).__name__}: {error}'


def environment():
    ort, ort_error = load_optional('onnxruntime')
    trt, trt_error = load_optional('torch_tensorrt')
    cuda = torch.cuda.is_available()
    probe = {
        'system': platform.platform(), 'torch': torch.__version__,
        'torch_cuda_build': torch.version.cuda, 'cuda_available': cuda,
        'cuda_device': torch.cuda.get_device_name(0) if cuda else None,
        'ort': ort.__version__ if ort else None,
        'ort_providers': ort.get_available_providers() if ort else [],
        'ort_error': ort_error,
        'torch_tensorrt': getattr(trt, '__version__', None),
        'torch_tensorrt_error': trt_error,
    }
    if platform.system() == 'Windows':
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            probe['cpu'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0]
        adapters = subprocess.run(
            ['reg', 'query', r'HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}',
             '/s', '/v', 'DriverDesc'], capture_output=True, text=True)
        probe['display_adapters'] = [line.split('REG_SZ', 1)[1].strip()
                                     for line in adapters.stdout.splitlines() if 'REG_SZ' in line]
    probe['nvidia_smi'] = shutil.which('nvidia-smi')
    return probe, ort, trt


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def make_session(ort, path, device, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    provider = 'CPUExecutionProvider'
    if device == 'cuda':
        provider = 'CUDAExecutionProvider'
        if provider not in ort.get_available_providers():
            raise RuntimeError(f'{provider} is unavailable')
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    providers = [(provider, {'use_tf32': '0'})] if device == 'cuda' else [provider]
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if session.get_providers()[0] != provider:
        raise RuntimeError(f'Unexpected execution providers: {session.get_providers()}')
    session.disable_fallback()
    return session


def bind_onnx(session, inputs, reference):
    if inputs.device.type == 'cpu':
        feed = {'input': inputs.numpy()}
        return lambda: session.run(['output'], feed)[0]
    output = torch.empty_like(reference)
    binding = session.io_binding()
    binding.bind_input('input', 'cuda', 0, np.float32, tuple(inputs.shape), inputs.data_ptr())
    binding.bind_output('output', 'cuda', 0, np.float32, tuple(output.shape), output.data_ptr())

    def run():
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return output

    return run


def plot_results(rows):
    sizes = sorted({row[3] for row in rows})
    batches = sorted({row[4] for row in rows})
    for by_size, metric, ylabel, title, filename in (
        (True, 7, 'Кадров в секунду (FPS)', 'FPS по размеру изображения', 'fps_by_image_size.png'),
        (False, 7, 'Кадров в секунду (FPS)', 'FPS по размеру батча', 'fps_by_batch_size.png'),
        (False, 9, 'Ускорение, раз', 'Ускорение относительно PyTorch', 'speedup_vs_pytorch.png'),
    ):
        panels, ticks = (batches, sizes) if by_size else (sizes, batches)
        fig, axes = plt.subplots((len(panels) + 1) // 2, 2, squeeze=False, figsize=(10, 7),
                                 layout='constrained')
        fig.suptitle(f"{title} · {rows[0][1].upper()}, {rows[0][2]}")
        for ax, panel in zip(axes.flat, panels):
            for backend in BACKENDS:
                points = {row[3 if by_size else 4]: row[metric] for row in rows
                          if row[0] == backend and row[4 if by_size else 3] == panel}
                if points:
                    ax.plot(ticks, [points.get(tick, np.nan) for tick in ticks], 'o-', label=backend)
            ax.set_title(f'Батч {panel}' if by_size else f'{panel} × {panel} пикс.')
            ax.set_xlabel('Сторона изображения, пикс.' if by_size else 'Изображений в батче')
            ax.set_ylabel(ylabel)
            ax.set_xticks(ticks)
            ax.grid(alpha=0.25)
            ax.legend()
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        fig.savefig(RESULTS / filename, dpi=145)
        plt.close(fig)


def benchmark(args, probe, ort, trt):
    device = args.device
    if device == 'auto':
        device = 'cuda' if probe['cuda_available'] else 'cpu'
    if device == 'cuda' and not probe['cuda_available']:
        raise SystemExit('CUDA is unavailable')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def synchronize():
        if device == 'cuda':
            torch.cuda.synchronize()

    unavailable = []
    raw = []
    rows = []
    for size in args.sizes:
        path = Path(f'weights/best_resnet18_{size}.pth')
        model = load_resnet18(path).to(device)
        session = None
        try:
            if ort is None:
                raise RuntimeError(probe['ort_error'])
            from core.torch_onnx import convert_to_onnx

            onnx_path = path.with_suffix('.onnx')
            convert_to_onnx(str(path), str(onnx_path), input_shape=(3, size, size),
                            max_batch_size=max(args.batches), opset_version=17)
            session = make_session(ort, onnx_path, device, args.threads)
        except Exception as error:
            unavailable.append(['ONNX Runtime', size, None, str(error)])
        if device != 'cuda' or trt is None:
            unavailable.append(['Torch-TensorRT', size, None,
                                'CUDA device required' if device != 'cuda' else probe['torch_tensorrt_error']])
        for batch in args.batches:
            generator = torch.Generator().manual_seed(args.seed)
            inputs = torch.randn((batch, 3, size, size), generator=generator).to(device)
            with torch.inference_mode():
                reference = model(inputs)
                runners = {'PyTorch': lambda: model(inputs)}
                if session is not None:
                    runners['ONNX Runtime'] = bind_onnx(session, inputs, reference)
                if device == 'cuda' and trt is not None:
                    try:
                        compiled = trt.compile(model, ir='dynamo', inputs=[inputs],
                                               enabled_precisions={torch.float32},
                                               disable_tf32=True, require_full_compilation=True)
                        runners['Torch-TensorRT'] = lambda: compiled(inputs)
                    except Exception as error:
                        unavailable.append(['Torch-TensorRT', size, batch, str(error)])
                for backend, run in runners.items():
                    try:
                        output = torch.as_tensor(run(), device=device)
                        torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-4)
                        elapsed, deviation, samples = measure_inference(
                            run, synchronize, args.warmup, args.repeats)
                    except Exception as error:
                        if backend == 'PyTorch':
                            raise
                        unavailable.append([backend, size, batch, str(error)])
                        continue
                    if backend == 'PyTorch':
                        baseline = elapsed
                    rows.append((backend, device, 'FP32', size, batch, elapsed,
                                 elapsed / batch, 1000 * batch / elapsed, deviation, baseline / elapsed))
                    raw.append({'backend': backend, 'size': size, 'batch': batch, 'samples_ms': samples})
                    print(f'{backend} {size} {batch}: {rows[-1][7]:.2f} FPS', flush=True)
    with (RESULTS / 'benchmark.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    write_json(RESULTS / 'benchmark_samples.json',
               {'settings': vars(args) | {'device': device}, 'samples': raw, 'unavailable': unavailable})
    plot_results(rows)


def main():
    parser = ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=SIZES)
    parser.add_argument('--batches', type=int, nargs='+', default=(1, 2, 4, 8))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if min(*args.batches, args.threads, args.warmup) < 1 or args.repeats < 20 or args.repeats % 10:
        parser.error('Positive batches, threads and warmups required; repeats must be a multiple of 10 and at least 20')
    RESULTS.mkdir(exist_ok=True)
    probe, ort, trt = environment()
    write_json(RESULTS / 'environment.json', probe)
    if args.probe:
        print(json.dumps(probe, ensure_ascii=True, indent=2))
    else:
        benchmark(args, probe, ort, trt)


if __name__ == '__main__':
    main()


