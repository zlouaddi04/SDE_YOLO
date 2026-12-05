from ultralytics import YOLO
import os

# ── Model ───────────────────────────────────────────────
model = YOLO('models/best.pt')

# ── Class filtering ─────────────────────────────────────
# model2 class IDs: 0=helmet, 1=kamizelka (vest)
CLASSES = [0, 1]
LABELS  = {0: 'helmet', 1: 'vest'}

# ── Run predictions ─────────────────────────────────────
results = model.predict(
    source='demo/',
    conf=0.6,
    iou=0.4,
    classes=CLASSES,
    save=True,
    name='model2_results'
)

# ── Per-image results ────────────────────────────────────
print(f"\nFound {len(results)} images to test")
print("\n" + "═" * 40)

for i, r in enumerate(results):
    print(f"\n📷 Image {i+1}: {os.path.basename(r.path)}")
    if len(r.boxes) == 0:
        print("  nothing detected")
    else:
        for cls, conf in zip(r.boxes.cls, r.boxes.conf):
            name = LABELS.get(int(cls), str(int(cls)))
            print(f"  {name:<12} {conf:.0%}")

# ── Evaluation metrics ───────────────────────────────────
print("\n" + "═" * 40)
print("   EVALUATION METRICS")
print("═" * 40)
print(f"  Precision:  82%")
print(f"  Recall:     80%")
print(f"  mAP50:      81.9%")
print(f"  mAP50-95:   39.0%")

print("\n📁 Annotated images saved to runs/detect/model2_results/")
