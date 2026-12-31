/home/c/cmsmwbot/CombineTF2CI/env/bin/python - <<'PY'
import sys, importlib.metadata as md
print(sys.version.split()[0])
for p in ["numpy", "scipy", "tensorflow", "tensorflow-probability", "h5py", "hist", "boost-histogram", "wums", "pytest"]:
    try:
        print(p, md.version(p))
    except Exception as e:
        print(p, "n/a", type(e).__name__)
PY
ls -la --time-style=long-iso /home/c/cmsmwbot/CombineTF2CI/env/lib64/python3.12/site-packages/ | grep -i "numpy\|scipy" | head
