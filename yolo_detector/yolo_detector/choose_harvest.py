#!/usr/bin/env python3

from pathlib import Path

import cv2
import numpy as np
import torch
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from fruit_msgs.msg import FruitBottom, FruitBottomArray


class ChooseHarvest(Node):
    """カメラ画像から収穫する果実をクリックで選び, その果実の mask / bottom を publish する.

    choose_yolo（摘果用: マスクを選んで /fruit_mask を出す）の収穫版.
    fruit_depth_direction + env_points（publish_on_mask）+ bottom_insert / sub_and_execute_harvest
    と組み合わせると, 選んだ果実に対して収穫動作が行われる.

      s / SPACE : 現在の画像を取り込み, 果実セグメンテーションと花落ち部検出を実行する.
                  同時に disparity_viewer に視差の計算を1回依頼する
      左クリック : 果実を選ぶ
      右クリック : 選んだ果実の花落ち部を手で指定し直す（検出できなかったとき用）
      ENTER / p : 選んだ果実を送る（ロボットが動く）. 送った後はライブ表示に戻る
      c         : 選択の解除
      l         : 取り込みを破棄してライブ表示に戻る
      q / ESC   : 終了
    """

    def __init__(self):
        super().__init__('choose_harvest')

        self.declare_parameter('seg_model_name', 'best')
        self.declare_parameter('bottom_model_name', 'bottom_pose')
        self.declare_parameter('conf_threshold', 0.25)
        self.declare_parameter('keypoint_index', 0)
        self.declare_parameter('visible_threshold', 0.5)
        # pose の bbox 内に含まれるマスク画素の割合がこれ未満なら, その果実の花落ち部とみなさない
        self.declare_parameter('min_mask_overlap', 0.5)
        self.declare_parameter('use_cuda', True)
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('mask_topic', '/fruit_mask')
        # 選ばなかった果実のマスクをまとめたもの. env_points が点群の other_fruit フィールドに使う
        self.declare_parameter('other_mask_topic', '/other_fruit_mask')
        self.declare_parameter('bottom_topic', '/fruit_bottom')
        self.declare_parameter('disparity_topic', '/disparity')
        # disparity_viewer の start_thinning_topic（既定 /start_thinning_d）
        self.declare_parameter('disparity_trigger_topic', '/start_thinning_d')
        # true なら, 取り込み後の視差画像が届くまで送信しない.
        # fruit_depth_direction は最新の視差画像と組にするので, 古い視差（前の姿勢）との組を防ぐ
        self.declare_parameter('wait_for_disparity', True)
        # 取り込んだ画像より少し古い stamp の視差画像も, 今回の依頼分とみなす [s]
        self.declare_parameter('disparity_stamp_tolerance', 0.5)
        self.declare_parameter('window_name', 'Choose Harvest')

        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.keypoint_index = int(self.get_parameter('keypoint_index').value)
        self.visible_threshold = float(self.get_parameter('visible_threshold').value)
        self.min_mask_overlap = float(self.get_parameter('min_mask_overlap').value)
        use_cuda = bool(self.get_parameter('use_cuda').value)
        left_topic = self.get_parameter('left_topic').value
        mask_topic = self.get_parameter('mask_topic').value
        other_mask_topic = self.get_parameter('other_mask_topic').value
        bottom_topic = self.get_parameter('bottom_topic').value
        disparity_topic = self.get_parameter('disparity_topic').value
        trigger_topic = self.get_parameter('disparity_trigger_topic').value
        self.wait_for_disparity = bool(self.get_parameter('wait_for_disparity').value)
        self.disparity_stamp_tolerance = float(
            self.get_parameter('disparity_stamp_tolerance').value
        )
        self.window_name = self.get_parameter('window_name').value

        self.device = 'cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')

        weights_dir = Path(get_package_share_directory('yolo_detector')) / 'weights'
        self.seg_model = self.load_model(weights_dir, self.get_parameter('seg_model_name').value)
        if self.seg_model is None:
            raise FileNotFoundError(f'Segmentation model not found in {weights_dir}')
        self.bottom_model = self.load_model(
            weights_dir, self.get_parameter('bottom_model_name').value
        )
        if self.bottom_model is None:
            self.get_logger().warn(
                'Bottom model not found: specify the bottom with right-click after selecting a fruit'
            )

        self.bridge = CvBridge()

        # ライブ画像
        self.latest_image = None
        self.latest_header = None
        # 取り込んだ画像と検出結果
        self.captured_image = None
        self.captured_header = None
        self.fruits = []
        self.selected = None
        self.manual_bottom = None
        self.disparity_ready = False

        self.mask_publisher = self.create_publisher(Image, mask_topic, 1)
        self.other_mask_publisher = self.create_publisher(Image, other_mask_topic, 1)
        self.bottom_publisher = self.create_publisher(FruitBottomArray, bottom_topic, 1)
        self.trigger_publisher = self.create_publisher(Bool, trigger_topic, 1)
        self.create_subscription(Image, left_topic, self.image_callback, 10)
        self.create_subscription(Image, disparity_topic, self.disparity_callback, 10)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self.create_timer(1.0 / 30.0, self.render)

        self.get_logger().info(
            f'ChooseHarvest ready: image={left_topic}, mask={mask_topic}, bottom={bottom_topic}, '
            f'disparity={disparity_topic}, trigger={trigger_topic}'
        )
        self.get_logger().info(
            's: capture / left-click: select fruit / right-click: set bottom manually / '
            'ENTER or p: send / c: clear / l: live / q: quit'
        )

    def load_model(self, weights_dir, name):
        path = weights_dir / f'{name}.pt'
        if not path.exists():
            return None
        model = YOLO(str(path))
        model.to(self.device)
        self.get_logger().info(f'Loaded YOLO model: {path}')
        return model

    # ---- 受信 ----
    def image_msg_to_bgr(self, msg):
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if image is None:
            return None

        encoding = msg.encoding.lower()
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if encoding == 'bgra8':
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if encoding == 'rgba8':
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        if encoding == 'rgb8':
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def image_callback(self, msg):
        try:
            image = self.image_msg_to_bgr(msg)
            if image is None or image.size == 0:
                self.get_logger().warn('Received empty image')
                return
            self.latest_image = image.copy()
            self.latest_header = msg.header
        except Exception as e:
            self.get_logger().error(f'image_callback failed: {e}')

    def disparity_callback(self, msg):
        if self.captured_header is None or self.disparity_ready:
            return
        dt = (
            Time.from_msg(msg.header.stamp) - Time.from_msg(self.captured_header.stamp)
        ).nanoseconds * 1e-9
        if dt >= -self.disparity_stamp_tolerance:
            self.disparity_ready = True
            self.get_logger().info(f'Disparity for the capture received (dt={dt:+.3f} s)')

    # ---- 取り込みと検出 ----
    def capture(self):
        if self.latest_image is None:
            self.get_logger().warn('No image yet')
            return

        self.captured_image = self.latest_image.copy()
        self.captured_header = self.latest_header
        self.selected = None
        self.manual_bottom = None
        self.disparity_ready = False

        # 視差の計算を先に依頼しておき, 検出と選択の間に計算させる
        self.trigger_publisher.publish(Bool(data=True))

        self.fruits = self.detect_fruits(self.captured_image)
        self.get_logger().info(
            f'Captured: {len(self.fruits)} fruits '
            f'(bottom visible: {sum(f["bottom"] is not None and f["bottom"]["visible"] for f in self.fruits)})'
        )

    def detect_fruits(self, image):
        h, w = image.shape[:2]
        # ultralytics は numpy 画像を BGR として扱う
        result = self.seg_model(image, conf=self.conf_threshold, verbose=False)[0]

        fruits = []
        if result.masks is not None:
            confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
            # masks.data は推論解像度（レターボックス込み）なので, 元画像座標の輪郭 masks.xy から作る
            for i, polygon in enumerate(result.masks.xy):
                if len(polygon) < 3:
                    continue
                contour = polygon.astype(np.int32)
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [contour], 1)
                area = int(np.count_nonzero(mask))
                if area == 0:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                fruits.append({
                    'mask': mask,
                    'contour': contour,
                    'area': area,
                    'bbox': (max(x, 0), max(y, 0), min(x + bw, w - 1), min(y + bh, h - 1)),
                    'conf': float(confs[i]) if i < len(confs) else 0.0,
                    'bottom': None,
                })

        if self.bottom_model is not None and fruits:
            self.associate_bottoms(fruits, self.detect_bottoms(image))
        return fruits

    def detect_bottoms(self, image):
        result = self.bottom_model(image, conf=self.conf_threshold, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        kpts_xy = result.keypoints.xy.cpu().numpy()
        kpts_conf = (
            result.keypoints.conf.cpu().numpy()
            if result.keypoints.conf is not None
            else np.ones(kpts_xy.shape[:2], dtype=np.float32)
        )

        k = self.keypoint_index
        bottoms = []
        for i in range(boxes.shape[0]):
            u, v = kpts_xy[i, k]
            kconf = float(kpts_conf[i, k])
            bottoms.append({
                'u': float(u),
                'v': float(v),
                'conf': kconf,
                # 未検出キーポイントは (0, 0) で返る
                'visible': bool(kconf >= self.visible_threshold and (u > 0.0 or v > 0.0)),
                'box': boxes[i, :4],
            })
        return bottoms

    def associate_bottoms(self, fruits, bottoms):
        # fruit_depth_direction と同じく, マスク画素を最も多く含む bbox の検出を対応付ける
        h, w = fruits[0]['mask'].shape
        for fruit in fruits:
            best, best_overlap = None, 0.0
            for b in bottoms:
                x1 = int(np.clip(np.floor(b['box'][0]), 0, w))
                y1 = int(np.clip(np.floor(b['box'][1]), 0, h))
                x2 = int(np.clip(np.ceil(b['box'][2]), 0, w))
                y2 = int(np.clip(np.ceil(b['box'][3]), 0, h))
                if x2 <= x1 or y2 <= y1:
                    continue
                overlap = np.count_nonzero(fruit['mask'][y1:y2, x1:x2]) / fruit['area']
                if overlap > best_overlap:
                    best, best_overlap = b, overlap
            if best is not None and best_overlap >= self.min_mask_overlap:
                fruit['bottom'] = best

    # ---- 操作 ----
    def mouse_callback(self, event, x, y, flags, userdata):
        if self.captured_image is None:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            # 重なっていれば小さい（手前にありそうな）方を選ぶ
            hits = [
                i for i, f in enumerate(self.fruits)
                if 0 <= y < f['mask'].shape[0] and 0 <= x < f['mask'].shape[1] and f['mask'][y, x]
            ]
            if not hits:
                self.get_logger().info('No fruit at clicked point')
                return
            self.selected = min(hits, key=lambda i: self.fruits[i]['area'])
            self.manual_bottom = None
            fruit = self.fruits[self.selected]
            b = fruit['bottom']
            self.get_logger().info(
                f'Selected fruit #{self.selected + 1}: pixels={fruit["area"]}, '
                + ('bottom=none' if b is None else
                   f'bottom=({b["u"]:.0f}, {b["v"]:.0f}) conf={b["conf"]:.2f} visible={b["visible"]}')
            )

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.selected is None:
                self.get_logger().warn('Select a fruit first')
                return
            mask = self.fruits[self.selected]['mask']
            if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]):
                self.get_logger().warn('Bottom must be inside the selected fruit')
                return
            self.manual_bottom = (x, y)
            self.get_logger().info(f'Manual bottom: ({x}, {y})')

    def current_bottom(self):
        # 送信に使う花落ち部 (u, v, conf)。手で指定したものを優先する
        if self.selected is None:
            return None
        if self.manual_bottom is not None:
            return (float(self.manual_bottom[0]), float(self.manual_bottom[1]), 1.0)
        b = self.fruits[self.selected]['bottom']
        if b is not None and b['visible']:
            return (b['u'], b['v'], b['conf'])
        return None

    def send(self):
        if self.selected is None:
            self.get_logger().warn('No fruit selected')
            return
        bottom_uv = self.current_bottom()
        if bottom_uv is None:
            self.get_logger().warn('Bottom is not visible: right-click to set it manually')
            return
        if self.wait_for_disparity and not self.disparity_ready:
            self.get_logger().warn('Waiting for disparity: is disparity_viewer running?')
            return

        fruit = self.fruits[self.selected]
        mask_msg = self.bridge.cv2_to_imgmsg(fruit['mask'] * 255, encoding='mono8')
        mask_msg.header = self.captured_header

        # 選ばなかった果実のマスク（なければ全て 0）. 選んだ果実と重なる画素は除く
        other = np.zeros_like(fruit['mask'])
        for i, f in enumerate(self.fruits):
            if i != self.selected:
                other |= f['mask']
        other[fruit['mask'] > 0] = 0
        other_mask_msg = self.bridge.cv2_to_imgmsg(other * 255, encoding='mono8')
        other_mask_msg.header = self.captured_header

        bottom = FruitBottom()
        bottom.u, bottom.v, bottom.keypoint_conf = bottom_uv
        bottom.visible = True
        # fruit_depth_direction はマスクと bbox の重なりで対応付けるので, マスクの外接矩形を bbox にする
        bottom.x1, bottom.y1, bottom.x2, bottom.y2 = (float(c) for c in fruit['bbox'])
        bottom.box_conf = fruit['conf']
        bottom_msg = FruitBottomArray()
        bottom_msg.header = self.captured_header
        bottom_msg.bottoms = [bottom]

        # env_points は /fruit_mask を受けた時点で点群を出すので, 他の果実のマスクを先に送る
        self.other_mask_publisher.publish(other_mask_msg)
        self.mask_publisher.publish(mask_msg)
        self.bottom_publisher.publish(bottom_msg)
        self.get_logger().info(
            f'Sent fruit #{self.selected + 1}: pixels={fruit["area"]}, '
            f'bottom=({bottom.u:.0f}, {bottom.v:.0f}), other fruits={len(self.fruits) - 1}'
        )
        # 収穫後は姿勢が変わるので, 次の果実は取り込み直してから選ぶ
        self.reset_capture()

    def reset_capture(self):
        self.captured_image = None
        self.captured_header = None
        self.fruits = []
        self.selected = None
        self.manual_bottom = None
        self.disparity_ready = False

    # ---- 表示 ----
    def render(self):
        if self.captured_image is not None:
            display = self.draw_capture()
        elif self.latest_image is not None:
            display = self.latest_image.copy()
            self.put_guide(display, 's / SPACE: capture')
        else:
            return

        cv2.imshow(self.window_name, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('s'), ord(' ')):
            self.capture()
        elif key in (13, 10, ord('p')):
            self.send()
        elif key == ord('c'):
            self.selected = None
            self.manual_bottom = None
        elif key == ord('l'):
            self.reset_capture()
        elif key in (ord('q'), 27):
            rclpy.shutdown()

    def draw_capture(self):
        display = self.captured_image.copy()

        if self.selected is not None:
            fruit = self.fruits[self.selected]
            color = np.zeros_like(display)
            color[fruit['mask'] > 0] = (0, 255, 0)
            display = cv2.addWeighted(display, 0.75, color, 0.25, 0)

        for i, fruit in enumerate(self.fruits):
            selected = i == self.selected
            cv2.drawContours(
                display, [fruit['contour']], -1,
                (0, 255, 0) if selected else (0, 255, 255), 2 if selected else 1
            )
            x1, y1 = fruit['bbox'][:2]
            cv2.putText(
                display, f'#{i + 1}', (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )
            b = fruit['bottom']
            if b is not None:
                cv2.circle(
                    display, (int(round(b['u'])), int(round(b['v']))), 6,
                    (0, 255, 0) if b['visible'] else (0, 0, 255), -1
                )

        if self.manual_bottom is not None:
            cv2.circle(display, self.manual_bottom, 8, (255, 0, 255), -1)

        if self.selected is None:
            guide = 'Left-click: select fruit  (l: live, s: recapture)'
        elif self.current_bottom() is None:
            guide = 'No visible bottom: right-click inside the fruit to set it'
        elif self.wait_for_disparity and not self.disparity_ready:
            guide = 'Waiting for disparity...'
        else:
            guide = 'ENTER / p: send (robot will move)  c: clear'
        self.put_guide(display, guide)

        status = 'disparity: ready' if self.disparity_ready else 'disparity: waiting'
        cv2.putText(
            display, status, (20, display.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 255, 0) if self.disparity_ready else (0, 165, 255), 2
        )
        return display

    @staticmethod
    def put_guide(display, text):
        cv2.putText(display, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ChooseHarvest()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
