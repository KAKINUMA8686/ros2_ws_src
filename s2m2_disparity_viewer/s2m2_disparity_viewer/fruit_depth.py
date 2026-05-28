#!/usr/bin/env python3

import os
import sys
import time
import cv2
import numpy as np
import torch
import threading

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge

# Add s2m2 to path
s2m2_path = os.path.join(
    os.path.dirname(__file__),
    '../../..',
    'external',
    's2m2'
)

if os.path.exists(os.path.join(s2m2_path, 'src')):
    sys.path.insert(0, os.path.join(s2m2_path, 'src'))

from s2m2.core.utils.model_utils import load_model, run_stereo_matching


class FruitDepth(Node):
    def __init__(self):
        super().__init__('fruit_depth')

        self.declare_parameter('model_type', 'S')
        self.declare_parameter('num_refine', 3)
        self.declare_parameter('use_cuda', True)
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('right_topic', '/zed/zed_node/right/color/rect/image')
        self.declare_parameter('mask_topic', '/fruit_mask')
        self.declare_parameter('center_topic', '/fruit_center')
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('fx', 1397.19)
        self.declare_parameter('fy', 1397.94)
        self.declare_parameter('cx', 1081.38)
        self.declare_parameter('cy', 612.923)
        self.declare_parameter('baseline', 62.9944)
        self.declare_parameter('show_debug_windows', True)

        model_type = self.get_parameter('model_type').value
        num_refine = self.get_parameter('num_refine').value
        use_cuda = self.get_parameter('use_cuda').value
        left_topic = self.get_parameter('left_topic').value
        right_topic = self.get_parameter('right_topic').value
        mask_topic = self.get_parameter('mask_topic').value
        center_topic = self.get_parameter('center_topic').value
        self.camera_frame = self.get_parameter('camera_frame').value
        self.fx = float(self.get_parameter('fx').value)
        self.fy = float(self.get_parameter('fy').value)
        self.cx = float(self.get_parameter('cx').value)
        self.cy = float(self.get_parameter('cy').value)
        self.baseline = float(self.get_parameter('baseline').value) / 1000.0
        self.show_debug_windows = bool(self.get_parameter('show_debug_windows').value)

        self.device = torch.device('cuda:0' if (use_cuda and torch.cuda.is_available()) else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')

        weights_path = os.path.join(
            s2m2_path,
            'weights',
            'pretrain_weights'
        )
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f'Weights not found: {weights_path}')

        self.model = load_model(weights_path, model_type, True, num_refine, self.device)
        self.model.eval()
        self.bridge = CvBridge()

        self.left_image = None
        self.right_image = None
        self.left_header = None
        self.right_header = None
        self.lock = threading.Lock()

        self.center_publisher = self.create_publisher(PointStamped, center_topic, 1)

        self.create_subscription(Image, left_topic, self.left_callback, 10)
        self.create_subscription(Image, right_topic, self.right_callback, 10)
        self.create_subscription(Image, mask_topic, self.mask_callback, 10)

        self.get_logger().info('FruitDepth node initialized')

    def left_callback(self, msg):
        try:
            left = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if left is None or left.size == 0:
                self.get_logger().warn('Received empty left image')
                return
            if left.ndim == 3 and left.shape[2] == 4:
                left = cv2.cvtColor(left, cv2.COLOR_BGRA2BGR)
            with self.lock:
                self.left_image = left.copy()
                self.left_header = msg.header
        except Exception as e:
            self.get_logger().error(f'left_callback failed: {e}')

    def right_callback(self, msg):
        try:
            right = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if right is None or right.size == 0:
                self.get_logger().warn('Received empty right image')
                return
            if right.ndim == 3 and right.shape[2] == 4:
                right = cv2.cvtColor(right, cv2.COLOR_BGRA2BGR)
            with self.lock:
                self.right_image = right.copy()
                self.right_header = msg.header
        except Exception as e:
            self.get_logger().error(f'right_callback failed: {e}')

    def mask_callback(self, msg):
        try:
            mask = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            if mask is None or mask.size == 0:
                self.get_logger().warn('Received empty mask image')
                return

            with self.lock:
                if self.left_image is None or self.right_image is None:
                    self.get_logger().debug('Waiting for left/right images before processing mask')
                    return
                left = self.left_image.copy()
                right = self.right_image.copy()

            if mask.shape != left.shape[:2]:
                mask = cv2.resize(mask, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)

            self.process_masked_depth(left, right, mask, msg.header)
        except Exception as e:
            self.get_logger().error(f'mask_callback failed: {e}')

    def process_masked_depth(self, left, right, mask, mask_header):
        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

        left_torch = (
            torch.from_numpy(left_rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            / 255.0
        ).to(self.device)
        right_torch = (
            torch.from_numpy(right_rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            / 255.0
        ).to(self.device)

        try:
            with torch.no_grad():
                pred_disp, _, _, _, _ = run_stereo_matching(self.model, left_torch, right_torch, self.device)
        except Exception as e:
            self.get_logger().error(f'stereo matching failed: {e}')
            return

        disp = pred_disp.squeeze().cpu().numpy().astype(np.float32)
        mask_bin = mask > 0

        if np.count_nonzero(mask_bin) < 10:
            self.get_logger().warn('Mask has too few pixels for sphere fitting')
            return

        disp_mask = np.logical_and(mask_bin, disp > 0)
        if np.count_nonzero(disp_mask) < 10:
            self.get_logger().warn('No valid disparity in mask region')
            return

        ys, xs = np.where(disp_mask)
        z = (self.fx * self.baseline) / disp[ys, xs]
        x = (xs.astype(np.float32) - self.cx) * z / self.fx
        y = (ys.astype(np.float32) - self.cy) * z / self.fy
        points = np.stack([x, y, z], axis=1)

        if points.shape[0] < 10:
            self.get_logger().warn('Not enough 3D points for sphere fit')
            return

        center, radius = self.fit_sphere(points)
        if center is None or np.isnan(radius):
            self.get_logger().warn('Sphere fitting failed')
            return

        image_u = float(center[0] * self.fx / center[2] + self.cx)
        image_v = float(center[1] * self.fy / center[2] + self.cy)

        point_msg = PointStamped()
        point_msg.header.stamp = self.get_clock().now().to_msg()
        point_msg.header.frame_id = self.camera_frame
        point_msg.point.x = image_u
        point_msg.point.y = image_v
        point_msg.point.z = float(center[2])
        self.center_publisher.publish(point_msg)
        self.get_logger().info(f'Published sphere center: u={image_u:.1f}, v={image_v:.1f}, z={center[2]:.3f} m')

        if self.show_debug_windows:
            overlay = left.copy()
            cv2.circle(overlay, (int(image_u), int(image_v)), 8, (0, 0, 255), 3)
            cv2.putText(
                overlay,
                f'Z={center[2]:.2f}m',
                (int(image_u) + 10, int(image_v) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.namedWindow('FruitDepth Overlay', cv2.WINDOW_NORMAL)
            cv2.imshow('FruitDepth Overlay', overlay)
            cv2.waitKey(1)

    def fit_sphere(self, points):
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        A = np.column_stack([x, y, z, np.ones_like(x)])
        b = -(x ** 2 + y ** 2 + z ** 2)
        try:
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except Exception as e:
            self.get_logger().error(f'sphere least squares failed: {e}')
            return None, np.nan

        a, b_val, c, d = sol
        center = np.array([-a / 2.0, -b_val / 2.0, -c / 2.0], dtype=np.float32)
        radius_sq = np.dot(center, center) - d
        if radius_sq <= 0:
            return center, np.nan
        return center, float(np.sqrt(radius_sq))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FruitDepth()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
