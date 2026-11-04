"""Populate the per-site raw tensor cache (all paper modalities + swirl mask) in parallel."""
import os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from common import COMPLEXES, IMAGE_MODALITIES, build_site_dataset, RAW_CACHE_DIR


def one(job):
    ck, sid = job
    t0 = time.time()
    ds = build_site_dataset(ck, sid, IMAGE_MODALITIES + ['pos'], stride=64, with_mask=True, with_transform=True)
    return f"{ck}/{sid}: {len(ds)} tiles in {time.time() - t0:.0f}s"


if __name__ == "__main__":
    jobs = [(ck, sid) for ck in COMPLEXES for sid in COMPLEXES[ck]['ids']]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        for r in p.imap_unordered(one, jobs):
            print(r, flush=True)
    print("cache dir:", RAW_CACHE_DIR, "files:", len(os.listdir(RAW_CACHE_DIR)))
