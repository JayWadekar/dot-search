"""Make all figures of the paper in figures/output/ (about 1 minute).  The schematics (Figs. 1, 4 and 5) need pdflatex."""
import shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; (HERE / 'output').mkdir(exist_ok=True)
for script in ('bbh', 'nsbh', 'method', 'two_detectors'):
    subprocess.run([sys.executable, f'{script}.py'], cwd=HERE, check=True)
for name in ('fig01_summary', 'fig04_matrix_operations', 'fig05_optimization_loop'):
    if not shutil.which('pdflatex'):
        print('skipped', name, '(no pdflatex)'); continue
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-output-directory', tmp, f'{name}.tex'], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        shutil.copy(f'{tmp}/{name}.pdf', HERE / 'output'); print('wrote', f'figures/output/{name}.pdf')
