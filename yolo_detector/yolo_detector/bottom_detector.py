#!/usr/bin/env python3

import threading
import time
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge

from fruit_msgs.msg import FruitBottom, FruitBottomArray


class BottomDetector(Node):
    def __init__(self):
        super().__init__('bottom_detector')

        # Parameters
        self.declare_parameter('model_name', 'bottom_pose')
        self.declare_parameter('conf_threshold', 0.25)
        self.declare_parameter('keypoint_index', 0)
        self.declare_parameter('visible_threshold', 0.5)
        self.declare_parameter('use_cuda', True)
        self.declare_parameter('save_debug_images', True)
        self.declare_parameter('start_thinning_topic', '/start_thinning')
        self.declare_parameter('bottom_topic', '/fruit_bottom')
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')

        model_name = self.get_parameter('model_name').value
        self.conf_threshold = self.get_parameter('conf_threshold').value
        self.keypoint_index = int(self.get_parameter('keypoint_index').value)
        self.visible_threshold = float(self.get_parameter('visible_threshold').value)
        use_cuda = self.get_parameter('use_cuda').value
        self.save_debug_images = bool(self.get_parameter('save_debug_images').value)
        start_thinning_topic = self.get_parameter('start_thinning_topic').value
        bottom_topic = self.get_parameter('bottom_topic').value
        left_topic = self.get_parameter('left_topic').value

        # Device
        self.device = 'cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')

        self.bridge = CvBridge()

        # State
        self.left_image = None
        self.latest_header = None
        self.pending_inference = False
        self.needs_processing = False
        self.processing = False
        self.image_lock = threading.Lock()

        # Publishers / Subscribers
        self.bottom_publisher = self.create_publisher(FruitBottomArray, bottom_topic, 1)
        self.create_subscription(
            Bool,
            start_thinning_topic,
            self.start_thinning_callback,
            10,
        )
        self.create_subscription(
            Image,
            left_topic,
            self.left_image_callback,
            10,
        )

        # Load YOLO-pose model from package weights
        share_dir = Path(get_package_share_directory('yolo_detector'))
        model_path = share_dir / 'weights' / f'{model_name}.pt'
        if not model_path.exists():
            raise FileNotFoundError(f'Model file not found: {model_path}')

        self.model = YOLO(str(model_path))
        self.model.to(self.device)
        self.get_logger().info(f'Loaded YOLO-pose model: {model_path}')

        self.processing_thread = threading.Thread(target=self.processing_loop, daemon=True)
        self.processing_thread.start()

        self.get_logger().info(
            f'BottomDetector initialized: left={left_topic}, bottom={bottom_topic}'
        )

    def left_image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

            if cv_image is None or getattr(cv_image, 'size', 0) == 0:
                self.get_logger().warn('Received empty left image')
                return

            if cv_image.ndim == 3 and cv_image.shape[2] == 4:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGRA2BGR)

            with self.image_lock:
                self.left_image = cv_image.copy()
                self.latest_header = msg.header

                if self.pending_inference:
                    self.needs_processing = True
                    self.pending_inference = False
                    self.get_logger().info('Pending inference triggered: needs_processing set to True')
        except Exception as e:
            self.get_logger().error(f'Failed to store left image: {e}')

    def start_thinning_callback(self, msg):
        with self.image_lock:
            if msg.data:
                self.get_logger().info('start_thinning enabled: will run detection once')
                self.pending_inference = True
                if self.left_image is not None:
                    self.needs_processing = True
                    self.pending_inference = False
            else:
                self.get_logger().info('start_thinning disabled: cancel pending inference')
                self.pending_inference = False
                self.needs_processing = False

    def processing_loop(self):
        while rclpy.ok():
            try:
                with self.image_lock:
                    if (
                        self.left_image is None
                        or self.processing
                        or not self.needs_processing
                    ):
                        time.sleep(0.01)
                        continue

                    self.processing = True
                    self.needs_processing = False
                    left = self.left_image.copy()
                    header = self.latest_header
                    self.get_logger().info('Starting single-shot pose inference')

                input_image = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
                results = self.model(input_image, conf=self.conf_threshold, device=self.device)
                result = results[0]

                bottoms = self._extract_bottoms(result)

                array_msg = FruitBottomArray()
                if header is not None:
                    array_msg.header = header
                array_msg.bottoms = bottoms
                self.bottom_publisher.publish(array_msg)
                self.get_logger().info(
                    f'Published {len(bottoms)} bottoms '
                    f'(visible={sum(b.visible for b in bottoms)})'
                )

                if self.save_debug_images:
                    self._save_debug_image(left, bottoms)

            except Exception as e:
                self.get_logger().error(f'Processing error: {e}')
            finally:
                with self.image_lock:
                    self.processing = False

            time.sleep(0.01)

    def _extract_bottoms(self, result):
        bottoms = []
        if result.boxes is None or len(result.boxes) == 0:
            self.get_logger().warn('No fruit detected')
            return bottoms
        if result.keypoints is None:
            self.get_logger().warn('No keypoints in result')
            return bottoms

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        boxes_conf = result.boxes.conf.cpu().numpy()
        kpts_xy = result.keypoints.xy.cpu().numpy()  # (N, K, 2)
        # kpt_shape が [K, 2] のモデルでは conf が None になる
        kpts_conf = (
            result.keypoints.conf.cpu().numpy()
            if result.keypoints.conf is not None
            else np.ones(kpts_xy.shape[:2], dtype=np.float32)
        )

        k = self.keypoint_index
        for i in range(boxes_xyxy.shape[0]):
            u, v = kpts_xy[i, k]
            kconf = float(kpts_conf[i, k])

            bottom = FruitBottom()
            bottom.u = float(u)
            bottom.v = float(v)
            bottom.keypoint_conf = kconf
            # 未検出キーポイントは (0, 0) で返る
            bottom.visible = bool(kconf >= self.visible_threshold and (u > 0.0 or v > 0.0))
            bottom.x1, bottom.y1, bottom.x2, bottom.y2 = (float(c) for c in boxes_xyxy[i, :4])
            bottom.box_conf = float(boxes_conf[i])
            bottoms.append(bottom)

        return bottoms

    def _save_debug_image(self, left, bottoms):
        overlay = left.copy()
        for b in bottoms:
            cv2.rectangle(
                overlay, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (255, 0, 0), 2
            )
            color = (0, 255, 0) if b.visible else (0, 0, 255)
            cv2.circle(overlay, (int(round(b.u)), int(round(b.v))), 8, color, -1)
            cv2.putText(
                overlay, f'{b.keypoint_conf:.2f}', (int(b.u) + 10, int(b.v)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
        try:
            save_dir = Path('~/bottom_detector').expanduser()
            os.makedirs(save_dir, exist_ok=True)
            ts = int(time.time() * 1000)
            cv2.imwrite(os.path.join(save_dir, f'{ts}_overlay.png'), overlay)
        except Exception as e:
            self.get_logger().warn(f'Failed to save debug images: {e}')


def main(args=None):
    rclpy.init(args=args)

    node = None
    try:
        node = BottomDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'BottomDetector error: {e}')
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
