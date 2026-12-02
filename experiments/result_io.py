"""Deterministic I/O and reference comparisons for the packaged experiments."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def read_json(path):
    """Read one explicit UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write_json(path,value):
    """Write finite JSON without platform-specific encoding defaults."""
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def csv_rows(path):
    """Read a recorded or regenerated table."""
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def digest(path):
    """Compute an explicit file's SHA-256."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def equivalent(expected,actual,location="value"):
    """Compare structured numeric records while allowing floating-point roundoff."""
    if isinstance(expected,dict):
        if not isinstance(actual,dict) or expected.keys()!=actual.keys():
            raise AssertionError("Different keys at "+location)
        for key in expected:
            equivalent(expected[key],actual[key],location+"."+str(key))
    elif isinstance(expected,list):
        if not isinstance(actual,list) or len(expected)!=len(actual):
            raise AssertionError("Different row counts at "+location)
        for index,(left,right) in enumerate(zip(expected,actual)):
            equivalent(left,right,location+"["+str(index)+"]")
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        if not isinstance(actual,(int,float)) or not math.isclose(expected,actual,rel_tol=1e-10,abs_tol=1e-12):
            raise AssertionError("Different numbers at "+location)
    elif expected!=actual:
        if isinstance(expected,str) and isinstance(actual,str):
            try:
                left,right=json.loads(expected),json.loads(actual)
            except (ValueError,TypeError):
                pass
            else:
                equivalent(left,right,location)
                return
        raise AssertionError("Different values at "+location)

def verify_package():
    """Check packaged sources and references without opening original final labels."""
    manifest=read_json(ROOT/"provenance/package_manifest.json")
    for relative,expected in manifest["sha256"].items():
        path=Path(relative)
        if path.is_absolute() or ".." in path.parts or path.name.lower()=="final_labels.json":
            raise ValueError("Invalid manifest entry")
        if digest(ROOT/path)!=expected:
            raise AssertionError("Packaged file changed: "+relative)
    return len(manifest["sha256"])

def compare_development(output):
    """Compare every compact development reference with regenerated results."""
    reference=ROOT/"results/development"
    checked=[]
    for path in sorted(reference.iterdir()):
        actual=Path(output)/path.name
        if path.suffix==".csv":
            equivalent(csv_rows(path),csv_rows(actual),path.name)
        elif path.suffix==".json":
            equivalent(read_json(path),read_json(actual),path.name)
        else:
            continue
        checked.append(path.name)
    return checked
