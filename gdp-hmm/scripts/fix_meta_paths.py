from pathlib import Path
import re
import pandas as pd

SRC = Path("meta_files/meta_data_local.csv")
DST = Path("meta_files/meta_data_windows.csv")

LINUX_ROOT = "/pct_ids/users/z004b27b/data/GDP-HMM_Challenge/"   # ends with /
WIN_ROOT   = Path(r"C:\Users\23K-0649\Desktop\gdp_hmm\gdp-hmm\big\disk\gdp_hmm_raw")

df = pd.read_csv(SRC)

# rows look like: <SITE>/<split>/<file>.npz   after stripping LINUX_ROOT
pat = re.compile(r"^(?P<site>[^/]+)/(?P<split>[^/]+)/(?P<file>[^/]+)$")

def rewrite(p: str) -> str:
    p = str(p).replace("\\", "/")
    if not p.startswith(LINUX_ROOT):
        raise ValueError(f"Unexpected path prefix: {p}")
    rel = p[len(LINUX_ROOT):]
    m = pat.match(rel)
    if not m:
        raise ValueError(f"Unparsable relative path: {rel}")
    site, split, fname = m.group("site"), m.group("split"), m.group("file")

    # Try site-aware layout first (HaN/train/...), fall back to flat (train/...)
    site_aware = WIN_ROOT / site / split / fname
    flat       = WIN_ROOT / split / fname
    if site_aware.exists():
        return str(site_aware)
    return str(flat)   # existence check happens below

df["npz_path"] = df["npz_path"].apply(rewrite)

missing = [p for p in df["npz_path"] if not Path(p).exists()]
if missing:
    print(f"WARNING: {len(missing)} / {len(df)} files do not exist locally. First 10:")
    for p in missing[:10]:
        print("  ", p)
    # breakdown by split+site so you can see which group is missing
    import collections
    miss_by = collections.Counter("/".join(Path(p).parts[-3:-1]) for p in missing)
    print("\nMissing breakdown (site/split):")
    for k, v in miss_by.most_common():
        print(f"  {k}: {v}")
else:
    print(f"OK — all {len(df)} paths exist.")

df.to_csv(DST, index=False)
print(f"Wrote {DST}")