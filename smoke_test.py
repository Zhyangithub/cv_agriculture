# 新建 D:\cv_agriculture\smoke_test.py
from ultralytics import YOLO
from pycocotools.coco import COCO

# 测试1：COCO API 能正常读取我们的 JSON
print("测试 COCO API 读取...")
coco = COCO(r"D:\cv_agriculture\data\FOD\data\annotations_split\instances_train.json")
print(f"  类别: {[c['name'] for c in coco.dataset['categories']]}")
print(f"  图片数: {len(coco.imgs)}")
print(f"  标注数: {len(coco.anns)}")

# 测试2：加载 YOLOv8n-seg 模型
print("\n测试模型加载...")
model = YOLO("yolov8n-seg.pt")
print(f"  模型加载成功: {type(model)}")
print("\n✅ 冒烟测试通过")