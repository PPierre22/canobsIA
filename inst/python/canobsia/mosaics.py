"""
Discovery of the orthomosaics produced by canobsR / canobspy.

canobsR names its orthomosaics <YYYYMMDD>_<site>_ORTHO[...].tif (e.g. 20261015_Bouamir_ORTHO_aligned.tif). The date
is taken from the first 8-digit group that is a valid date; files whose name contains "mask" are ignored.
"""
import datetime
import os
import re

TIF_EXT = (".tif", ".tiff")
_DATE = re.compile(r"(?<!\d)(\d{4})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)")


def date_of(path):
    """Date (ISO string) found in the file name, or None."""
    for m in _DATE.finditer(os.path.basename(path)):
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            continue
    return None


def find(inputs, pattern=None):
    """
    List of the orthomosaics in `inputs` (files and/or folders, not recursive), sorted by date then name.

    Returns a list of dicts {path, name, date}. `pattern`: optional regular expression the file name must match.
    """
    if isinstance(inputs, str):
        inputs = [inputs]
    files = []
    for x in inputs:
        if os.path.isdir(x):
            files += [os.path.join(x, f) for f in os.listdir(x)]
        elif os.path.isfile(x):
            files.append(x)
        else:
            raise FileNotFoundError(f"no file or folder {x}")
    rx = re.compile(pattern) if pattern else None
    out = []
    for f in files:
        name = os.path.basename(f)
        if not name.lower().endswith(TIF_EXT) or "mask" in name.lower():
            continue
        if rx and not rx.search(name):
            continue
        out.append({"path": os.path.abspath(f).replace("\\", "/"), "name": name, "date": date_of(name)})
    out.sort(key=lambda d: (d["date"] or "9999", d["name"]))
    return out
