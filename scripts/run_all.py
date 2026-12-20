"""Train (if needed) and evaluate both methods on all 15 MVTec AD categories."""
import csv
import subprocess
import sys
from pathlib import Path

from mvtec_ad.evaluate import run_evaluation

CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
              "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


def main():
    rows = []
    for cat in CATEGORIES:
        # train the AE only if there's no checkpoint yet
        if not Path(f"checkpoints/ae_{cat}.pt").exists():
            print(f"=== training AE on {cat} ===")
            with open(f"results/train_ae_{cat}.log", "w") as log:
                subprocess.run([sys.executable, "-m", "mvtec_ad.train", "--category", cat], 
                               stdout=log, check=True)
        ae_img, ae_pix = run_evaluation(cat, method="ae")
        pc_img, pc_pix = run_evaluation(cat, method="patchcore", sampling="coreset")
        rows.append({"category": round(cat, 4), "ae_image": round(ae_img, 4), "ae_pixel": round(ae_pix, 4),
                     "pc_image": round(pc_img, 4), "pc_pixel": round(pc_pix, 4)})
        print(f"{cat:12s} AE {ae_img:.3f}/{ae_pix:.3f} | PatchCore {pc_img:.3f}/{pc_pix:.3f}")

    metrics = ["ae_image", "ae_pixel", "pc_image", "pc_pixel"]
    mean_row = {"category": "mean"}
    for m in metrics:
        mean_row[m] = sum(r[m] for r in rows) / len(rows)
    rows.append(mean_row)
    print(f"{'mean':12s} AE {mean_row['ae_image']:.3f}/{mean_row['ae_pixel']:.3f} | "
          f"PatchCore {mean_row['pc_image']:.3f}/{mean_row['pc_pixel']:.3f}")

    Path("results").mkdir(exist_ok=True)
    with open("results/results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved results/results.csv")


if __name__ == "__main__":
    main()

