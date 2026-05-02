import time
import subprocess
from pathlib import Path

print("Dang cho qua trinh xay dung do thi ASSISTments 2012 hoan tat...")

while True:
    try:
        with open("results/tables/graph_statistics.csv", "r") as f:
            content = f.read()
            if "assist2012" in content:
                break
    except FileNotFoundError:
        pass
    time.sleep(30)

print("Do thi da hoan tat! Tu dong chuyen sang huan luyen mo hinh DKT va GKT...")
subprocess.run(["python", "-m", "src.experiments.run_overall"])
print("Hoan thanh huan luyen cac mo hinh co so!")
