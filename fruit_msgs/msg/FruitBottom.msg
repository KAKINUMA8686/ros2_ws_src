# 花落ち部（果実のおしり）の1検出分
# 画像座標 (left rectified image, pixel)
float32 u
float32 v
# キーポイントの信頼度 (YOLO-pose keypoint conf)
float32 keypoint_conf
# keypoint_conf がしきい値以上なら true（花落ち部が見えている）
bool visible
# 果実 bbox (xyxy, pixel) とその信頼度。マスクとの対応付けに使う
float32 x1
float32 y1
float32 x2
float32 y2
float32 box_conf
