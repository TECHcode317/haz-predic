import os, sys, time, json, math, random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from tqdm.notebook import tqdm
import cv2
import tensorflow as tf
import tensorflow_hub as hub
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


DATA_ROOT = Path('/content/its_data')
DATA_ROOT.mkdir(parents=True, exist_ok=True)
SAMPLES = DATA_ROOT / 'samples'
SAMPLES.mkdir(parents=True, exist_ok=True)
SAMPLE_VIDEO = SAMPLES / 'sample_street.mp4'
if not SAMPLE_VIDEO.exists():
    print("Downloading a short sample video (demo)...")
    !wget -q -O /content/its_data/samples/sample_street.mp4 https://github.com/ultralytics/assets/releases/download/v0.0/video1.mp4
print("Using video:", SAMPLE_VIDEO)


MOT_ROOT = Path('/content/MOT17')


def show_image_bgr(img_bgr, figsize=(12,6), title=None):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=figsize)
    if title: plt.title(title)
    plt.axis('off'); plt.imshow(img); plt.show()

def save_image_bgr(path, img_bgr):
    cv2.imwrite(str(path), img_bgr)

def draw_text(img, text, xy, color=(255,255,255), size=0.6, thickness=2):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


print("Loading TF-Hub SSD MobileNet V2 detector (may take a moment)...")

detector_handle = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
detector = hub.load(detector_handle)
print("Detector loaded.")


COCO_LABELS = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane', 6: 'bus',
    7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light', 11: 'fire hydrant',
   
}

MAP_TO_TARGET = {
    'person': 'pedestrian',
    'bicycle': 'cyclist',
    'car': 'car',
    'motorcycle': 'motorcycle',
    'truck': 'truck',
    'bus': 'truck'
}

def run_detector_on_image(img_bgr, score_threshold=0.35):
    """Run TF-Hub SSD on a BGR image. Returns list of detections: (x1,y1,x2,y2, class_name, score)"""

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    input_tensor = tf.convert_to_tensor([img_rgb], dtype=tf.uint8)
    result = detector(input_tensor)
    
    boxes = result['detection_boxes'].numpy()[0]  
    scores = result['detection_scores'].numpy()[0]
    classes = result['detection_classes'].numpy()[0].astype(int)
    detections = []
    for b, s, c in zip(boxes, scores, classes):
        if s < score_threshold: continue
        ymin, xmin, ymax, xmax = b
        x1 = int(xmin * w); y1 = int(ymin * h); x2 = int(xmax * w); y2 = int(ymax * h)
        coco_name = COCO_LABELS.get(c, None)
        mapped = MAP_TO_TARGET.get(coco_name, None)
        detections.append((x1,y1,x2,y2, mapped if mapped else 'other', float(s)))
    return detections


print("Building embedding backbone (MobileNetV2 small) for prototypes & few-shot.")
IMG_SIZE = (96, 96)
base = tf.keras.applications.MobileNetV2(input_shape=(*IMG_SIZE,3), include_top=False, weights='imagenet', pooling='avg')
embed_model = tf.keras.Sequential([
    tf.keras.layers.Input((*IMG_SIZE,3)),
    tf.keras.applications.mobilenet_v2.preprocess_input,
    base
])
embed_model.trainable = False
print("Embedding model ready.")

def crop_and_resize_rgb(img_bgr, box, size=IMG_SIZE):
    x1,y1,x2,y2 = box
    h, w = img_bgr.shape[:2]
    x1, x2 = max(0,int(x1)), min(w-1,int(x2))
    y1, y2 = max(0,int(y1)), min(h-1,int(y2))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0: return None
    crop = cv2.resize(crop, size)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return crop_rgb

def embed_batch(imgs_rgb):
    arr = np.stack([img.astype(np.float32) for img in imgs_rgb])
    return embed_model.predict(arr, verbose=0)


def compute_prototypes(support_dict):
    
    protos = {}
    for label, imgs in support_dict.items():
        if len(imgs) == 0: continue
        emb = embed_batch(imgs)
        proto = np.mean(emb, axis=0)
        protos[label] = proto
    return protos

def proto_predict(crop_rgb, prototypes):
    emb = embed_batch([crop_rgb])[0]
    best_label, best_dist = None, float('inf')
    for lbl, proto in prototypes.items():
        d = np.linalg.norm(emb - proto)
        if d < best_dist:
            best_dist = d; best_label = lbl
    return best_label, best_dist


print("Collecting a small support set (few-shot) by sampling video frames and auto-cropping detections.")
SUPPORT_PER_CLASS = 5
support = defaultdict(list)
care_classes = ['pedestrian','cyclist','car','truck','motorcycle','hazard']
cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
sample_idxs = list(range(0, max(1, min(100, frame_count)), max(1, (frame_count//10) if frame_count>10 else 1)))
if not sample_idxs:
    sample_idxs = [0]
for fid in sample_idxs:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ret, frame = cap.read()
    if not ret: continue
    frame = cv2.resize(frame, (1280,720))
    dets = run_detector_on_image(frame, score_threshold=0.4)
    for x1,y1,x2,y2,label,score in dets:
        if label in care_classes and len(support[label]) < SUPPORT_PER_CLASS:
            crop = crop_and_resize_rgb(frame, (x1,y1,x2,y2))
            if crop is not None:
                support[label].append(crop)
   
    cond = all(len(support[c])>=SUPPORT_PER_CLASS for c in care_classes if c!='hazard')
    if cond: break
cap.release()
for c in care_classes:
    print(f"Support samples for {c}: {len(support[c])}")


if len(support['hazard']) < 3:
    print("Simulating a few 'hazard' support samples (demo).")
    
    for k in list(support.keys()):
        if k!='hazard' and len(support['hazard'])<3 and len(support[k])>0:
            support['hazard'].append(support[k].pop(0))


print("Computing prototypes (class centroids in embedding space).")
prototypes = compute_prototypes(support)
print("Prototypes computed for classes:", list(prototypes.keys()))


print("Converting embedding model to TFLite (attempting quantized conversion; fallback to float).")
tflite_path = '/content/its_embed.tflite'
try:
    concrete = tf.function(lambda x: embed_model(x)).get_concrete_function(tf.TensorSpec([1,*IMG_SIZE,3], tf.float32))
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    def rep_data():
        for _ in range(50):
            img = np.random.randint(0,255, size=(*IMG_SIZE,3), dtype=np.uint8).astype(np.float32)
            yield [img]
    converter.representative_dataset = rep_data
    tflite_model = converter.convert()
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print("Saved quantized TFLite embedding to:", tflite_path)
except Exception as e:
    print("Quantized conversion failed:", e, "\nTrying float fallback.")
    try:
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
        tflite_model = converter.convert()
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print("Saved float32 TFLite embedding to:", tflite_path)
    except Exception as e2:
        print("TFLite conversion failed entirely:", e2)

file = '/content/prototypes_its.json'
with open(proto_file, 'w') as f:
    json.dump({k: v.tolist() for k,v in prototypes.items()}, f)
print("Saved prototypes to:", proto_file)


print("Setting up lightweight tracker and event heuristics.")

class CentroidTracker:
    def __init__(self, max_lost=10):  
        self.next_object_id = 1
        self.objects = {} 
        self.lost = {}     
        self.traces = {}   
        self.max_lost = max_lost

    def update(self, detections):
      
        centroids = []
        boxes = []
        labels = []
        for (x1,y1,x2,y2,label) in detections:
            cx = int((x1+x2)/2); cy = int((y1+y2)/2)
            centroids.append((cx,cy))
            boxes.append((x1,y1,x2,y2)); labels.append(label)
        if len(self.objects)==0:
            for c, b, l in zip(centroids, boxes, labels):
                oid = self.next_object_id; self.next_object_id += 1
                self.objects[oid] = c; self.lost[oid] = 0; self.traces[oid] = [c]
            return self.objects, self.traces, labels
        
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())
        D = np.zeros((len(object_centroids), len(centroids)), dtype=np.float32)
        for i,oc in enumerate(object_centroids):
            for j,cc in enumerate(centroids):
                D[i,j] = math.hypot(oc[0]-cc[0], oc[1]-cc[1])
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        assigned_cols = set()
        for r,c in zip(rows, cols):
            if c in assigned_cols: continue
            oid = object_ids[r]
            self.objects[oid] = centroids[c]
            self.lost[oid] = 0
            self.traces[oid].append(centroids[c])
            assigned_cols.add(c)
        
        for j in range(len(centroids)):
            if j not in assigned_cols:
                oid = self.next_object_id; self.next_object_id += 1
                self.objects[oid] = centroids[j]; self.lost[oid]=0; self.traces[oid]=[centroids[j]]
        
        assigned_ids = [object_ids[r] for r,c in zip(rows, cols) if c in assigned_cols]
        for oid in list(self.objects.keys()):
            if oid not in assigned_ids and oid not in set(self.objects.keys()):
               
                pass
            
        return self.objects, self.traces, labels

def detect_sudden_events_from_traces(traces, time_delta=1/30.0, speed_thresh_px_s=200, decel_thresh=400):
    
    events = []
    for oid, trace in traces.items():
        if len(trace) >= 3:
            (x0,y0),(x1,y1),(x2,y2) = trace[-3], trace[-2], trace[-1]
            v0 = math.hypot(x1-x0, y1-y0) / time_delta
            v1 = math.hypot(x2-x1, y2-y1) / time_delta
            accel = (v1 - v0) / time_delta
            if v1 > speed_thresh_px_s and accel < -decel_thresh:
                events.append({'type':'sudden_decel','id':oid,'v':v1,'accel':accel})
            
            if abs(y2-y1) > 40:
                events.append({'type':'vertical_shift','id':oid})
    return events


print("Running demo pipeline on sample video frames... (detect -> prototype classify -> track -> events -> visualize)")

cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
N = 120 
frame_idx = 0
tracker = CentroidTracker()
annotated_frames = []
pipeline_times = []
class_counts = Counter()

while frame_idx < N:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.resize(frame, (1280,720))
    t0 = time.time()
    dets_raw = run_detector_on_image(frame, score_threshold=0.4)
    
    dets_for_tracking = []
    for (x1,y1,x2,y2,label,score) in dets_raw:
       
        crop = crop_and_resize_rgb(frame, (x1,y1,x2,y2))
        if crop is None: continue
        cls = label
        if label in prototypes:
            cls_pred, dist = proto_predict(crop, prototypes)
            cls = cls_pred if cls_pred is not None else label
        dets_for_tracking.append((x1,y1,x2,y2,cls))
        class_counts[cls] += 1
    
    objs, traces, labels = tracker.update(dets_for_tracking)
    
    events = detect_sudden_events_from_traces(traces)
    t1 = time.time()
    pipeline_times.append(t1-t0)
    
    vis = frame.copy()
   
    for (x1,y1,x2,y2,cls) in dets_for_tracking:
        color = (0,0,255) if cls=='hazard' else (int(hash(cls)%180)+50, 200, 50)
        cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
        draw_text(vis, f"{cls}", (x1, max(15,y1-6)), color=(255,255,255))
    
    for oid, center in objs.items():
        cx, cy = center
        cv2.circle(vis, (int(cx),int(cy)), 4, (255,0,0), -1)
        draw_text(vis, f"ID:{oid}", (int(cx)+6, int(cy)-6))
        
        tr = traces.get(oid, [])
        for i in range(1, len(tr)):
            cv2.line(vis, tr[i-1], tr[i], (100,100,255), 2)
    
    y = 30
    for e in events:
        draw_text(vis, str(e), (10,y), color=(0,0,255))
        y += 18
    annotated_frames.append(vis)
    frame_idx += 1

cap.release()
print("Done processing frames:", len(annotated_frames))
if pipeline_times:
    print("Average pipeline time per frame (s):", np.mean(pipeline_times))


if annotated_frames:
    show_image_bgr(annotated_frames[len(annotated_frames)//2], title="Annotated sample frame")


print("Visualizing class population and edge-energy simulation (heuristic).")
print("Class counts (approx):", dict(class_counts))

if pipeline_times:
    cumulative = np.cumsum(pipeline_times)
    plt.figure(figsize=(10,3))
    plt.plot(cumulative, range(len(cumulative)))
    plt.xlabel('Cumulative time (s)')
    plt.ylabel('Frame index')
    plt.title('Processing timeline')
    plt.show()


avg_frame_time = np.mean(pipeline_times) if pipeline_times else 0.1
avg_crops = max(1, sum(class_counts.values())//max(1,len(annotated_frames)))

cpu_power = 2.0  
tinyml_power = 0.4  

sim_cpu_energy = avg_frame_time * cpu_power
sim_tinyml_energy = (0.02 * avg_crops) * tinyml_power
print(f"Estimated energy per frame (heuristic): full CPU pipeline ≈ {sim_cpu_energy:.3f} J, TinyML embedding ≈ {sim_tinyml_energy:.3f} J")


if annotated_frames:
    out_video = '/content/its_annotated_demo.mp4'
    h, w = annotated_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_video, fourcc, 15, (w,h))
    for f in annotated_frames:
        out.write(f)
    out.release()
    print("Saved annotated demo video to:", out_video)
else:
    out_video = None

print("TFLite embedding model saved at (if conversion succeeded):", tflite_path)
print("Prototypes saved at:", proto_file)


print("\n--- Summary & Next Steps ---")
print("This prototype uses:")
print(" - TF-Hub  ")
print(" -  embedding backbone for prototypes")
print(" -  few-shot classification")
print(" - TFLite conversion for TinyML embedding ")
print(" - Simple centroid tracker + heuristic sudden-event detection")
print(" 1) Provide/label actual hazard events in MOT17 (or curated frames).")
print(" 2) Replace simulated hazard support samples with true labeled support set.")
print(" 3) Train an episodic Prototypical Network (trainable embedding) with data augmentation.")
print(" 4) Benchmark TFLite on the target smartphone and measure real latency & energy.")
print("\nIf you'd like, I can now:")
print(" - add an episodic training loop (Prototypical Network training) rather than frozen embeddings,")

