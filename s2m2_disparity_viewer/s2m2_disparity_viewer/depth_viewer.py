#!/usr/bin/env python3

import os
import sys
import cv2
import numpy as np
import torch
import threading

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber

from geometry_msgs.msg import PoseStamped

# Add s2m2 to path
s2m2_path = os.path.join(os.path.dirname(__file__), '../../..', 'external', 's2m2')
if os.path.exists(os.path.join(s2m2_path, 'src')):
    sys.path.insert(0, os.path.join(s2m2_path, 'src'))

from s2m2.core.utils.model_utils import load_model, run_stereo_matching


class DepthClickViewer(Node):
    def __init__(self):
        super().__init__('depth_click_viewer')

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')

        self.display_scale = 0.5

        # モデルロード
        weights_path = os.path.join(s2m2_path, 'weights', 'pretrain_weights')
        self.model = load_model(weights_path, 'S', True, 3, self.device)
        self.model.eval()

        self.bridge = CvBridge()

        # ZED 2K
        self.calib = {
            'fx': 1397.19,
            'fy': 1397.94,
            'cx': 1081.38,
            'cy': 612.923,
            'baseline': 62.9944 / 1000.0
        }

        self.left_image = None
        self.right_image = None
        self.lock = threading.Lock()

        # ===== Publisher =====
        self.pose_pub = self.create_publisher(PoseStamped, '/clicked_pose', 10)
        self.camera_frame = "camera_link"

        # Subscriber
        left_sub = Subscriber(self, Image, '/zed/zed_node/left/color/rect/image')
        right_sub = Subscriber(self, Image, '/zed/zed_node/right/color/rect/image')

        sync = ApproximateTimeSynchronizer([left_sub, right_sub], 10, 0.1)
        sync.registerCallback(self.callback)

        cv2.namedWindow("Left Image")
        cv2.setMouseCallback("Left Image", self.on_mouse)

    def callback(self, left_msg, right_msg):
        if left_msg is None or right_msg is None:
            self.get_logger().warn('Received None message for left or right image')
            return

        if left_msg.width == 0 or left_msg.height == 0 or len(left_msg.data) == 0:
            self.get_logger().warn('Received empty left image message')
            return
        if right_msg.width == 0 or right_msg.height == 0 or len(right_msg.data) == 0:
            self.get_logger().warn('Received empty right image message')
            return

        try:
            left = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='bgr8')
            right = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return

        if left is None or right is None:
            self.get_logger().warn('Converted image is None')
            return

        if left.size == 0 or right.size == 0:
            self.get_logger().warn('Converted image has zero size')
            return

        with self.lock:
            self.left_image = left
            self.right_image = right

        display = cv2.resize(left, None, fx=self.display_scale, fy=self.display_scale)

        cv2.imshow("Left Image", display)
        cv2.waitKey(1)

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        x_orig = int(x / self.display_scale)
        y_orig = int(y / self.display_scale)

        with self.lock:
            if self.left_image is None or self.right_image is None:
                print("No image yet")
                return

            left = self.left_image.copy()
            right = self.right_image.copy()

        print(f"\n--- CLICK at display({x},{y}) -> original({x_orig},{y_orig}) ---")

        # RGB変換
        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

        # tensor化
        left_torch = torch.from_numpy(left_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        right_torch = torch.from_numpy(right_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        left_torch = left_torch.to(self.device)
        right_torch = right_torch.to(self.device)

        # 推論
        with torch.no_grad():
            pred_disp, _, _, _, _ = run_stereo_matching(
                self.model, left_torch, right_torch, self.device
            )

        disp = pred_disp.cpu().numpy()

        if y_orig >= disp.shape[0] or x_orig >= disp.shape[1]:
            print("Out of bounds")
            return

        d = disp[y_orig, x_orig]

        if d <= 0:
            print("Invalid disparity")
            return

        fx = self.calib['fx']
        fy = self.calib['fy']
        cx = self.calib['cx']
        cy = self.calib['cy']
        baseline = self.calib['baseline']

        Z = (baseline * fx) / d
        X = (x_orig - cx) * Z / fx
        Y = (y_orig - cy) * Z / fy

        print(f"disparity: {d:.3f}")
        print(f"X: {X:.3f} m, Y: {Y:.3f} m, Z: {Z:.3f} m")

        # ===== PoseStamped publish =====
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = self.camera_frame

        pose_msg.pose.position.x = float(X)
        pose_msg.pose.position.y = float(Y)
        pose_msg.pose.position.z = float(Z)

        # ★ とりあえず単位クォータニオン（向きなし）
        pose_msg.pose.orientation.x = 0.0
        pose_msg.pose.orientation.y = 0.0
        pose_msg.pose.orientation.z = 0.0
        pose_msg.pose.orientation.w = 1.0

        self.pose_pub.publish(pose_msg)

        # ===== 表示 =====
        vis = cv2.resize(left, None, fx=self.display_scale, fy=self.display_scale)
        cv2.circle(vis, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(vis, f"{Z:.2f}m", (x+10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Left Image", vis)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = DepthClickViewer()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()