import subprocess, sys
sys.path.insert(0, "/app")
from inventory import Inventory
from report import markdown_table
i = Inventory(); i.add("b", 2, 1.5); i.add("a", 5, 2.0); i.add("b", 1, 3.0)
assert abs(i.total_value() - 19.0) < 1e-9, i.total_value()
assert i.low_stock(4) == ["b"], i.low_stock(4)
i.remove("a", 5); assert i.low_stock(100) == ["b"]
for bad, exc in ((("x", 1), KeyError), (("b", 9), ValueError)):
    try:
        i.remove(*bad); raise SystemExit(f"no {exc.__name__}")
    except exc:
        pass
t = markdown_table(i).strip().splitlines()
assert t[0].replace(" ", "") == "|name|qty|price|value|", t[0]
assert "3.00" in t[2] and "9.00" in t[2], t[2]
r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd="/app", capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-500:]
print("CHECK OK")
