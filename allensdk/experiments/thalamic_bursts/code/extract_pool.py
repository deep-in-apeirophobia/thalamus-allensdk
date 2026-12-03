"""Extract every fully downloaded, not yet extracted session, N at a time.

Each session runs in its own `extract.py` subprocess so allensdk memory is returned after
every file. Usage: python extract_pool.py <nwb_dir> <out_dir> <hashes.json> <n_workers>
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ready(nwb_dir: Path, out_dir: Path, sid: str) -> bool:
    nwb = nwb_dir / sid / f"ecephys_session_{sid}.nwb"
    return (nwb.exists() and not Path(str(nwb) + ".aria2").exists()
            and not (out_dir / sid / "meta.json").exists())


def main() -> None:
    nwb_dir, out_dir, hash_file, n = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    todo = [s for s in sorted(json.loads(Path(hash_file).read_text())) if ready(nwb_dir, out_dir, s)]
    if not todo:
        return

    def run(sid: str) -> int:
        cmd = [sys.executable, str(HERE / "extract.py"), str(nwb_dir), str(out_dir), hash_file, sid]
        return subprocess.run(cmd).returncode

    with ThreadPoolExecutor(n) as pool:
        for sid, rc in zip(todo, pool.map(run, todo)):
            print(sid, "rc", rc, flush=True)


if __name__ == "__main__":
    main()
