#!/usr/bin/env python3

import threading
import time
from pathlib import Path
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


class FruitDetector(Node):
    def __init__(self):
        super().__init__('fruit_detector')

        # Parameters
        self.declare_parameter('model_name', 'best')
        self.declare_parameter('conf_threshold', 0.25)
        self.declare_parameter('use_cuda', True)
        self.declare_parameter('start_thinning_topic', '/start_thinning')
        self.declare_parameter('mask_topic', '/fruit_mask')
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('right_topic', '/zed/zed_node/right/color/rect/image')

        model_name = self.get_parameter('model_name').value
        self.conf_threshold = self.get_parameter('conf_threshold').value
        use_cuda = self.get_parameter('use_cuda').value
        start_thinning_topic = self.get_parameter('start_thinning_topic').value
        mask_topic = self.get_parameter('mask_topic').value
        left_topic = self.get_parameter('left_topic').value
        right_topic = self.get_parameter('right_topic').value

        # Device
        self.device = 'cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')

        # Load YOLO model from package weights
        model_path = Path(__file__).parent / 'weights' / f'{model_name}.pt'
        if not model_path.exists():
            raise FileNotFoundError(f'Model file not found: {model_path}')

        self.model = YOLO(str(model_path))
        self.model.to(self.device)
        self.get_logger().info(f'Loaded YOLO model: {model_path}')

        self.bridge = CvBridge()

        # State
        self.left_image = None
        self.right_image = None
        self.latest_header = None
        self.pending_inference = False
        self.needs_processing = False
        self.processing = False
        self.image_lock = threading.Lock()

        # Publishers / Subscribers
        self.mask_publisher = self.create_publisher(Image, mask_topic, 1)
        self.start_thinning_subscriber = self.create_subscription(
            Bool,
            start_thinning_topic,
            self.start_thinning_callback,
            10,
        )
        self.left_image_subscriber = self.create_subscription(
            Image,
            left_topic,
            self.left_image_callback,
            10,
        )
        self.right_image_subscriber = self.create_subscription(
            Image,
            right_topic,
            self.right_image_callback,
            10,
        )

        self.processing_thread = threading.Thread(target=self.processing_loop, daemon=True)
        self.processing_thread.start()

        self.get_logger().info('FruitDetector node initialized')

    def left_image_callback(self, msg):
        self._store_image(msg, side='left')

    def right_image_callback(self, msg):
        self._store_image(msg, side='right')

    def _store_image(self, msg, side: str):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

            if cv_image is None or getattr(cv_image, 'size', 0) == 0:
                self.get_logger().warn(f'Received empty {side} image')
                return

            if cv_image.ndim == 3 and cv_image.shape[2] == 4:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGRA2BGR)

            with self.image_lock:
                if side == 'left':
                    self.left_image = cv_image.copy()
                    self.latest_header = msg.header
                    # self.get_logger().info('Stored left image')
                else:
                    self.right_image = cv_image.copy()
                    # self.get_logger().info('Stored right image')

                # If a pending single-shot inference was requested, trigger it when both images are available
                if self.pending_inference and self.left_image is not None and self.right_image is not None:
                    self.needs_processing = True
                    self.pending_inference = False
                    self.get_logger().info('Pending inference triggered: needs_processing set to True')
        except Exception as e:
            self.get_logger().error(f'Failed to store {side} image: {e}')

    def start_thinning_callback(self, msg):
        if msg.data:
            self.get_logger().info('start_thinning enabled: will run detection once')
            with self.image_lock:
                self.pending_inference = True
                self.get_logger().info(f'pending_inference={self.pending_inference}, left_exists={self.left_image is not None}, right_exists={self.right_image is not None}')
                if self.left_image is not None and self.right_image is not None:
                    self.needs_processing = True
                    self.pending_inference = False
                    self.get_logger().info('Images already available: needs_processing set to True')
        else:
            self.get_logger().info('start_thinning disabled: cancel pending inference')
            with self.image_lock:
                self.pending_inference = False
                self.get_logger().info('pending_inference cleared')

    def processing_loop(self):
        while rclpy.ok():
            try:
                with self.image_lock:
                    if (
                        self.left_image is None
                        or self.right_image is None
                        or self.processing
                        or not self.needs_processing
                    ):
                        time.sleep(0.01)
                        continue

                    self.processing = True
                    self.needs_processing = False
                    left = self.left_image.copy()
                    right = self.right_image.copy()
                    header = self.latest_header
                    self.get_logger().info('Starting single-shot inference')

                input_image = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
                results = self.model(input_image, conf=self.conf_threshold, device=self.device)
                result = results[0]

                mask = self._build_mask(left.shape[:2], result)

                # Ensure mask matches left image size
                if mask.shape != left.shape[:2]:
                    mask = cv2.resize(mask, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)

                mask_msg = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
                if header is not None:
                    mask_msg.header = header
                self.mask_publisher.publish(mask_msg)
                self.get_logger().info('Published mask image')

                # Debug info
                try:
                    self.get_logger().info(f'mask dtype={mask.dtype} min={int(mask.min())} max={int(mask.max())} shape={mask.shape} left_shape={left.shape} left_dtype={left.dtype}')
                except Exception:
                    pass

                # Visualization - color only masked pixels red and draw boxes
                mask_color = np.zeros_like(left)
                mask_color[mask > 0] = (0, 0, 255)

                overlay = left.copy()
                if mask.max() > 0:
                    # blended colored area for masked pixels only
                    blended = (0.7 * left + 0.3 * mask_color).astype(np.uint8)
                    overlay[mask > 0] = blended[mask > 0]

                # also draw bounding boxes from detection results (if available)
                try:
                    if hasattr(result, 'boxes') and len(result.boxes) > 0:
                        xyxy = result.boxes.xyxy.cpu().numpy()
                        for x1, y1, x2, y2, *_ in xyxy:
                            cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                except Exception:
                    pass
                # cv2.imshow('FruitDetector Left', left)
                # cv2.imshow('FruitDetector Right', right)
                # cv2.imshow('FruitDetector Mask', mask)
                cv2.namedWindow('FruitDetector Overlay', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('FruitDetector Overlay', 1280, 720)
                cv2.imshow('FruitDetector Overlay', overlay)

                # Save debug images to /tmp for offline inspection
                try:
                    save_dir = '/tmp/fruit_detector'
                    os.makedirs(save_dir, exist_ok=True)
                    ts = int(time.time() * 1000)
                    left_path = os.path.join(save_dir, f'{ts}_left.png')
                    mask_path = os.path.join(save_dir, f'{ts}_mask.png')
                    overlay_path = os.path.join(save_dir, f'{ts}_overlay.png')
                    cv2.imwrite(left_path, left)
                    cv2.imwrite(mask_path, mask)
                    cv2.imwrite(overlay_path, overlay)
                    self.get_logger().info(f'Saved debug images: {left_path}, {mask_path}, {overlay_path}')
                except Exception as e:
                    self.get_logger().warn(f'Failed to save debug images: {e}')
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    rclpy.shutdown()
                    break

            except Exception as e:
                self.get_logger().error(f'Processing error: {e}')
            finally:
                with self.image_lock:
                    self.processing = False

            time.sleep(0.01)

    def _build_mask(self, shape, result):
        mask = np.zeros(shape, dtype=np.uint8)

        if hasattr(result, 'boxes') and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
            largest_idx = int(np.argmax(areas))
            x1, y1, x2, y2 = xyxy[largest_idx]
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cv2.rectangle(mask, (x1, y1), (x2, y2), color=255, thickness=-1)

        return mask


def main(args=None):
    rclpy.init(args=args)

    node = None
    try:
        node = FruitDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'FruitDetector error: {e}')
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
