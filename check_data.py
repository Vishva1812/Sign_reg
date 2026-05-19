import os
path = "data"
for d in os.listdir(path):
    full = os.path.join(path, d)
    if os.path.isdir(full):
        print(f"  {d}: {len(os.listdir(full))} sequences")
