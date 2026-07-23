from pathlib import Path

import os

bastion_types = [
    "bridge",
    "housing",
    "treasure",
    "stables"
]

for bastion_type in bastion_types:
    for path in Path(f"data/bastion/train/{bastion_type}").iterdir():
        match_id = str(path).split("/")[-1].split("_")[0]

        test_dir = Path(f"data/bastion/test/{bastion_type}")
        test_file = test_dir / f"{match_id}_0001.png"

        if test_file.exists():
            print("bad")
            os.remove(path)
