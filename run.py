"""Reproduce the analysis in a clean checkout. Stop on the first failed step."""
from pathlib import Path
import os,subprocess,sys
if not __debug__:
    raise RuntimeError('Run without -O to keep integrity checks active.')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
for step in ['download','experiment','control','summarize','adaptive','audit','check','adaptive_plot','figure']:
    print('Running',step,flush=True)
    args=['--all'] if step=='download' else []
    subprocess.run([sys.executable,step+'.py',*args],cwd=Path(__file__).resolve().parent,check=True)
