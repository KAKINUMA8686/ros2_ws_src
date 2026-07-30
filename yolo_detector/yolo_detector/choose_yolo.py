#!/usr/bin/env python3

from pathlib import Path

import cv2
import numpy as np
import torch
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class ChooseYOLO(Node):
    def __init__(self):
        super().__init__('choose_yolo')

        self.declare_parameter('model_name', 'best')
        self.declare_parameter('conf_threshold', 0.25)
        self.declare_parameter('use_cuda', True)
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('mask_topic', '/fruit_mask')
        self.declare_parameter('window_name', 'Choose YOLO Mask')

        model_name = self.get_parameter('model_name').value
        self.conf_threshold = self.get_parameter('conf_threshold').value
        use_cuda = self.get_parameter('use_cuda').value
        left_topic = self.get_parameter('left_topic').value
        mask_topic = self.get_parameter('mask_topic').value
        self.window_name = self.get_parameter('window_name').value

        self.device = 'cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')

        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_header = None
        self.latest_overlay = None
        self.latest_masks = []
        self.selected_mask = None
        self.selected_mask_label = None

        self.mask_publisher = self.create_publisher(Image, mask_topic, 1)
        self.create_subscription(Image, left_topic, self.image_callback, 10)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self.create_timer(1.0 / 30.0, self.render)

        share_dir = Path(get_package_share_directory('yolo_detector'))
        model_path = share_dir / 'weights' / f'{model_name}.pt'
        if not model_path.exists():
            raise FileNotFoundError(f'Model file not found: {model_path}')

        self.model = YOLO(str(model_path))
        self.model.to(self.device)
        self.get_logger().info(f'Loaded YOLO model: {model_path}')
        self.get_logger().info(
            f'ChooseYOLO ready: image={left_topic}, mask={mask_topic}'
        )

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
        if encoding == 'bgr8':
            return image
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
            self.latest_overlay, self.latest_masks = self._run_detection(image)
        except Exception as e:
            self.get_logger().error(f'image_callback failed: {e}')

    def _run_detection(self, image):
        results = self.model(image, conf=self.conf_threshold, stream=False, verbose=False)
        result = results[0]

        overlay = image.copy()
        masks = []

        # if result.masks is not None:
        #     masks_tensor = result.masks.data
        #     if masks_tensor is not None and len(masks_tensor) > 0:
        #         masks_np = masks_tensor.cpu().numpy()
        #         for mask_array in masks_np:
        #             if mask_array.shape[:2] != image.shape[:2]:
        #                 mask_array = cv2.resize(
        #                     mask_array,
        #                     (image.shape[1], image.shape[0]),
        #                     interpolation=cv2.INTER_NEAREST,
        #                 )
        #             mask_bin = (mask_array > 0.5).astype(np.uint8)
        #             if np.count_nonzero(mask_bin) == 0:
        #                 continue
        #             masks.append(mask_bin)

        #             contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        #             cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)

        if result.masks is not None:
            for polygon in result.masks.xy:

                # 元画像サイズのmaskを作る
                mask = np.zeros(image.shape[:2], dtype=np.uint8)

                # polygon -> int32
                contour = polygon.astype(np.int32)

                # mask生成
                cv2.fillPoly(mask, [contour], 1)

                if np.count_nonzero(mask) == 0:
                    continue

                masks.append(mask)

                # overlay表示
                cv2.drawContours(
                    overlay,
                    [contour],
                    -1,
                    (0, 255, 255),
                    1
                )

        if hasattr(result, 'boxes') and len(result.boxes) > 0:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                conf = float(box.conf[0].cpu().item())
                cv2.putText(
                    overlay,
                    f'{conf:.2f}',
                    (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )

        return overlay, masks

    def mouse_callback(self, event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for idx, mask in enumerate(self.latest_masks):
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x] > 0:
                self.selected_mask = mask.astype(np.uint8)
                self.selected_mask_label = f'mask_{idx + 1}'
                self.publish_mask()
                self.get_logger().info(f'Selected {self.selected_mask_label} at ({x}, {y})')
                return

        self.get_logger().info('No mask selected at clicked point')

    def make_mask(self):
        if self.selected_mask is None:
            return None
        return self.selected_mask.astype(np.uint8)

    def publish_mask(self):
        mask = self.make_mask()
        if mask is None:
            return

        mask_msg = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
        if self.latest_header is not None:
            mask_msg.header = self.latest_header

        self.mask_publisher.publish(mask_msg)
        self.get_logger().info(
            f'Published selected mask: pixels={int(np.count_nonzero(mask))}'
        )

    def render(self):
        if self.latest_overlay is None and self.latest_image is None:
            return

        display = self.latest_overlay.copy() if self.latest_overlay is not None else self.latest_image.copy()
        if self.selected_mask is not None:
            selected_color = np.zeros_like(display)
            selected_color[self.selected_mask > 0] = (0, 255, 0)
            display = cv2.addWeighted(display, 0.75, selected_color, 0.25, 0)

            contours, _ = cv2.findContours(self.selected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display, contours, -1, (0, 255, 0), 2)
            label = self.selected_mask_label or 'selected'
            cv2.putText(display, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.putText(display, 'Click a YOLO mask to select', (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow(self.window_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            self.publish_mask()
        elif key == ord('c'):
            self.selected_mask = None
            self.selected_mask_label = None
        elif key == ord('q') or key == 27:
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ChooseYOLO()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
