from ultralytics import YOLO
import glob

model = YOLO('best.pt')

# grab all images in the demo folder
images = glob.glob('demo/*.jpg')
print(f"Found {len(images)} images to test")

# run detection
results = model.predict(
    source='demo/',
    conf=0.5,
    save=True        # saves annotated images to runs/detect/predict/
)

# print what was detected in each image
for i, r in enumerate(results):
    print(f"\n--- Image {i+1}: {images[i]} ---")
    for cls, conf in zip(r.boxes.cls, r.boxes.conf):
        print(f"  {model.names[int(cls)]}: {conf:.0%}")
