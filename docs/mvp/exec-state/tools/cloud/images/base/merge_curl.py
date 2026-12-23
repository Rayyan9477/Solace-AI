"""Install Debian's own curl package into this image from a donor image mounted at /donor (no apt mirror needed).

It copies the files of curl and of the dependencies this image lacks, and registers them with dpkg, so that
`apt-get install curl` in the service Dockerfiles finds curl installed. Packages this image already has are left alone.
"""
import os, re, shutil, subprocess
from pathlib import Path

DONOR = Path("/donor")
STATUS = "var/lib/dpkg/status"
INFO = "var/lib/dpkg/info"


def stanzas(root):
    out = {}
    for block in (Path(root) / STATUS).read_text().strip().split("\n\n"):
        out[re.search(r"^Package: (.+)$", block, re.M)[1]] = block
    return out


def depends(block):
    names = []
    for field in re.findall(r"^(?:Pre-)?Depends: (.+)$", block, re.M):
        for alt in field.split(","):
            names.append([re.split(r"[\s(:]", a.strip())[0] for a in alt.split("|")])
    return names


have, donor = stanzas("/"), stanzas(DONOR)
todo, need = ["curl"], []
while todo:
    name = todo.pop()
    if name in have or name in need:
        continue
    need.append(name)
    for alternatives in depends(donor[name]):
        if not any(a in have for a in alternatives):
            todo.append(next(a for a in alternatives if a in donor))

for name in sorted(need):
    arch = re.search(r"^Architecture: (.+)$", donor[name], re.M)[1]
    base = next(b for b in (f"{name}:{arch}", name) if (DONOR / INFO / f"{b}.list").exists())
    for line in (DONOR / INFO / f"{base}.list").read_text().splitlines():
        rel = line.lstrip("/")
        # Debian 13 is merged-/usr: resolve only the parent, so links such as /lib and /usr/lib64 stay links.
        src, dst = DONOR / rel, Path("/") / rel
        if rel in ("", ".") or not os.path.lexists(src):  # docs that the slim image leaves out
            continue
        if src.is_dir() and not src.is_symlink():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst, follow_symlinks=False)
    for meta in (DONOR / INFO).glob(f"{base}.*"):
        shutil.copy2(meta, Path("/") / INFO / meta.name)
    print("merged", name, re.search(r"^Version: (.+)$", donor[name], re.M)[1])

with open(Path("/") / STATUS, "a") as fh:
    for name in sorted(need):
        fh.write("\n" + donor[name] + "\n")
subprocess.run(["ldconfig"], check=True)
subprocess.run(["dpkg", "--audit"], check=True)
subprocess.run(["apt-get", "check"], check=True)  # refuses unmet version requirements
