"""Add only projection spans and failed user-code line numbers to the pinned CAD worker."""
import os
from pathlib import Path


def prepare(directory):
    os.umask(0o077)
    source = Path('/data/lzh/vllm_rft')
    directory.mkdir(parents=True, exist_ok=True)
    worker = (source / 'cad_worker_a6000.py').read_text()
    changes = {
        '                pngs = render_8views_png_bytes(shape)': '''                from render_8views import DEFAULT_CAM_DIRS, _camera_basis, tessellate_shape
                vertices = tessellate_shape(shape)[0]
                report['projection_spans'] = [[float((vertices @ axis).max() - (vertices @ axis).min())
                    for axis in _camera_basis(cam)[:2]] for cam in DEFAULT_CAM_DIRS]
                pngs = render_8views_png_bytes(shape)''',
        '                "traceback": traceback.format_exc()[-1200:],': '''                "cad_lines": [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<cadquery>"],
                "traceback": traceback.format_exc()[-1200:],''',
    }
    for original, replacement in changes.items():
        if worker.count(original) != 1:
            raise ValueError('Sandbox worker version differs from audited worker')
        worker = worker.replace(original, replacement)
    for name, content in [('cad_worker_a6000.py', worker),
                          ('cad_worker_bridge.py', (source / 'cad_worker_bridge.py').read_text())]:
        dest = directory / name
        if dest.exists() and dest.read_text() == content:
            continue
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(content)
        tmp.replace(dest)


if __name__ == '__main__':
    prepare(Path(__file__).resolve().parent / 'geometry_sandbox')
