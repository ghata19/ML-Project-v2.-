from pathlib import Path
import joblib

print("Checking all subgroup joblibs at project root:")
for c in range(4):
    p = Path(f"subgroup_{c}_model.joblib")
    if p.exists():
        art = joblib.load(p)
        size_mb = p.stat().st_size / 1024 / 1024
        print(f"  Cluster {c}: ✓ size={size_mb:.1f}MB  rule={art.get('rule')}  "
              f"n_features={art.get('n_features')}  "
              f"train_threshold={art.get('train_threshold'):.4f}")
    else:
        print(f"  Cluster {c}: ✗ MISSING")