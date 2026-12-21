import hashlib, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "tm_scratch/repo_clone/scripts"))
import numpy as np, banks, tm_fast
rng = np.random.RandomState(0)
X = rng.randint(0, 2, (3000, 64)).astype(np.uint32); y = (((X[:, 0] & X[:, 1]) | X[:, 2]) + 2 * X[:, 3]).astype(np.uint32)
np.random.seed(42)
tm = banks.make_tm({"clauses": 200, "T": 50, "s": 5.0})
for _ in range(3): tm.fit(X, y)
m = tm_fast.extract_tm(tm)
h = hashlib.sha256(pickle.dumps(m) if not isinstance(m, dict) else b"".join(np.ascontiguousarray(v).tobytes() if hasattr(v, "tobytes") else repr(v).encode() for k, v in sorted(m.items())))
print("model hash", h.hexdigest()[:16], "pred hash", hashlib.sha256(np.asarray(tm.predict(X)).tobytes()).hexdigest()[:16])
