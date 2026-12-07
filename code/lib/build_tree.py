import csv
import io
import os
import re
import shutil
import stat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(ROOT), "pipeline_codes_20261113")
TREE = os.path.join(ROOT, "_tree")
PAPER = os.path.join(TREE, "paper", "main", "journal")
J = os.path.join(TREE, "Journal_")


def _find(*names):
    """First existing path among candidates (the stage folders were zipped one level deep)."""
    for n in names:
        p = os.path.join(SRC, *n) if isinstance(n, tuple) else os.path.join(SRC, n)
        if os.path.exists(p):
            return p
    return None


def _copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):                      # overwrite in place (Windows may lock folders)
        try:
            os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
    shutil.copyfile(src, dst)


def _copy_dir(src, dst, exts=None):
    for root, _, files in os.walk(src):
        if "__pycache__" in root:
            continue
        for f in files:
            if exts and not f.lower().endswith(exts):
                continue
            s = os.path.join(root, f)
            _copy(s, os.path.join(dst, os.path.relpath(s, src)))


def _patch(path):
    """Point every hard-coded D: root at the rebuilt tree."""
    with io.open(path, encoding="utf-8") as fh:
        s = fh.read()
    t = s
    # Forward slashes, and the replacement given as a function: a Windows path such as
    # c:\Users\... must not pass through re.sub's escape processing, or "\U" breaks Python.
    fwd = lambda p: repr(p.replace("\\", "/"))
    paper_root = fwd(os.path.join(TREE, "paper"))
    j_root = fwd(J)
    # os.path.join("D:", os.sep, "paper", ...)  and  ("D:", os.sep, "Journal_", ...)
    t = re.sub(r'os\.path\.join\(\s*"D:"\s*,\s*os\.sep\s*,\s*"paper"',
               lambda mm: "os.path.join(%s" % paper_root, t)
    t = re.sub(r'os\.path\.join\(\s*"D:"\s*,\s*os\.sep\s*,\s*"Journal_"',
               lambda mm: "os.path.join(%s" % j_root, t)
    # string literals "D:/paper/..." used as paths in code (not in prose)
    t = re.sub(r'(["\'])D:/paper/([^"\']*)\1',
               lambda mm: fwd(os.path.join(TREE, "paper", *mm.group(2).split("/"))), t)
    t = re.sub(r'(["\'])D:/Journal_/([^"\']*)\1',
               lambda mm: fwd(os.path.join(J, *mm.group(2).split("/"))), t)
    if t != s:
        with io.open(path, "w", encoding="utf-8") as fh:
            fh.write(t)
        return True
    return False


def build(verbose=True):
    if not os.path.isdir(SRC):
        raise SystemExit("source folder not found: %s" % SRC)
    # Best effort only: on Windows, OneDrive or Explorer can hold a folder open and refuse its
    # deletion. That is harmless, because every file is overwritten below and re-patched.
    if os.path.isdir(TREE):
        shutil.rmtree(TREE, ignore_errors=True)

    # 1. every bundled file to its original location (MANIFEST.csv)
    with io.open(os.path.join(SRC, "MANIFEST.csv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            src = os.path.join(SRC, *row["path_in_bundle"].split("/"))
            org = row["origin"]
            if org.startswith("D:/paper/main/journal/"):
                dst = os.path.join(PAPER, *org[len("D:/paper/main/journal/"):].split("/"))
            else:
                dst = os.path.join(J, *org.split("/"))
            _copy(src, dst)

    # 2. the frozen stage code and data
    for s in ("Stage 1", "Stage 2", "Stage 3"):
        d = _find((s, s), s)
        if d is None:
            raise SystemExit("missing %s in %s" % (s, SRC))
        _copy_dir(os.path.join(d, "code"), os.path.join(PAPER, s, "code"), (".py",))
    st1 = _find(("Stage 1", "Stage 1"), "Stage 1")
    _copy_dir(os.path.join(st1, "data"), os.path.join(PAPER, "Stage 1", "data"), (".npz",))

    # 3. the plant model, the weather file, the converter module, the settings
    _copy(_find("Phase4_Seasonal_Colab.py"),
          os.path.join(PAPER, "conference", "Phase4_Seasonal_Colab.py"))
    csvf = os.path.join(st1, "data", "pvgis_hurghada_2005_2023.csv")
    _copy(csvf, os.path.join(PAPER, "weather", "pvgis_hurghada_2005_2023.csv"))
    _copy(_find("Journal_Code.py"), os.path.join(J, "Journal_Code", "Journal_Code.py"))
    if _find("settings.py"):
        _copy(_find("settings.py"), os.path.join(J, "settings.py"))

    # 4. the production forecasts (plant B, residual LSTM, 24 h)
    fdir = _find(("forecasts", "forecasts"), "forecasts")
    _copy_dir(fdir, os.path.join(J, "Fix", "forecasts"), (".npy",))

    # 5. rewrite the D: roots
    n = 0
    for root, _, files in os.walk(TREE):
        for f in files:
            if f.endswith(".py") and _patch(os.path.join(root, f)):
                n += 1
    with io.open(os.path.join(TREE, "BUILT_FROM.txt"), "w", encoding="utf-8") as fh:
        fh.write(SRC + "\n")
    if verbose:
        print("tree rebuilt in %s (%d files re-pointed from D:)" % (TREE, n))


def stale():
    if not os.path.isdir(SRC):
        return False
    stamp = os.path.join(TREE, "BUILT_FROM.txt")
    if not os.path.exists(stamp):
        return True
    t = os.path.getmtime(stamp)
    if os.path.getmtime(os.path.abspath(__file__)) > t:      # the builder itself changed
        return True
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith((".py", ".csv")) and os.path.getmtime(os.path.join(root, f)) > t:
                return True
    return False


if __name__ == "__main__":
    build()
