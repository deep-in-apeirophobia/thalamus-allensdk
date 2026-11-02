import hashlib, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H = json.load(open("/data/vbn/hashes.json"))
def blake(p):
    b = hashlib.blake2b()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): b.update(c)
    return b.hexdigest()
def check(sid):
    d = Path(f"/data/vbn/sessions/{sid}")
    canon = d / f"ecephys_session_{sid}.nwb"
    cands = sorted(p for p in d.glob("ecephys_session_*.nwb") if not Path(str(p) + ".aria2").exists())
    good = None
    for p in cands:
        if good is None and blake(p) == H[sid]["hash"]:
            good = p
    for p in d.iterdir():
        if p != good: p.unlink()
    if good is not None and good != canon: good.rename(canon)
    return sid, good is not None
with ProcessPoolExecutor(6) as ex:
    for sid, ok in ex.map(check, sorted(H)):
        print(sid, "OK" if ok else "BAD", flush=True)
