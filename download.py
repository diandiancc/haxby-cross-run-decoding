"""OpenNeuro ds000105. Run python3 download.py for one run, or add --all for all functional scans."""
from pathlib import Path
import hashlib, subprocess, argparse, concurrent.futures
base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--all', action='store_true')
args = parser.parse_args()
def fetch(row):
    key, size, checksum = row.split('\t')
    if not args.all and '/func/' in key and 'sub-1_task-objectviewing_run-01_' not in key:
        return
    dest = base / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    def valid(path):
        return path.exists() and path.stat().st_size == int(size) and hashlib.md5(path.read_bytes()).hexdigest() == checksum
    if not valid(dest):
        tmp = dest.with_suffix(dest.suffix + '.part')
        if tmp.exists() and tmp.stat().st_size >= int(size):
            tmp.unlink()
        subprocess.run(['curl','-fsSL','--retry','4','--connect-timeout','20','--speed-limit','1000','--speed-time','60','-C','-','-o',str(tmp),'https://s3.amazonaws.com/openneuro.org/'+key],check=True)
        if not valid(tmp):
            raise ValueError('Checksum failed: '+key)
        tmp.replace(dest)
    print('Verified', key, flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
    list(pool.map(fetch, (base/'files.tsv').read_text().splitlines()))
