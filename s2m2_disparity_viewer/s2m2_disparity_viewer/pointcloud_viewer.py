#!/usr/bin/env python3

import os
import sys
import time
import cv2
import numpy as np
import torch
import threading
from struct import pack

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from std_msgs.msg import Header

# Add s2m2 to path
s2m2_path = os.path.join(os.path.dirname(__file__), '../../..', 'external', 's2m2')
if os.path.exists(os.path.join(s2m2_path, 'src')):
    sys.path.insert(0, os.path.join(s2m2_path, 'src'))

from s2m2.core.utils.model_utils import load_model, run_stereo_matching


class PointCloudViewer(Node):
    def __init__(self):
        super().__init__('pointcloud_viewer')

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')

        # モデルロード
        weights_path = os.path.join(s2m2_path, 'weights', 'pretrain_weights')
        self.model = load_model(weights_path, 'S', True, 3, self.device)
        self.model.eval()

        self.bridge = CvBridge()

        # ZEDパラメータ
        self.calib = {
            'fx': 1397.19,
            'fy': 1397.94,
            'cx': 1081.38,
            'cy': 612.923,
            'baseline': 62.9944 / 1000.0
        }

        self.left_image = None
        self.right_image = None
        self.timestamp = None
        self.frame_id = "zed_camera_link"

        self.lock = threading.Lock()
        self.processing = False
        self.needs_processing = False

        # Publisher
        self.pointcloud_pub = self.create_publisher(PointCloud2, '/pointcloud', 10)

        # Subscriber
        left_sub = Subscriber(self, Image, '/zed/zed_node/left/color/rect/image')
        right_sub = Subscriber(self, Image, '/zed/zed_node/right/color/rect/image')

        sync = ApproximateTimeSynchronizer([left_sub, right_sub], 10, 0.1)
        sync.registerCallback(self.callback)

        # 処理スレッド（1本）
        threading.Thread(target=self.loop, daemon=True).start()

        self.get_logger().info('PointCloud Viewer initialized')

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
            self.timestamp = left_msg.header.stamp
            self.frame_id = left_msg.header.frame_id
            self.needs_processing = True

    def loop(self):
        while rclpy.ok():
            if self.needs_processing and not self.processing:
                self.processing = True
                self.needs_processing = False
                self.process_stereo()
                self.processing = False
            time.sleep(0.01)

    def process_stereo(self):
        with self.lock:
            if self.left_image is None or self.right_image is None:
                return

            left = self.left_image.copy()
            right = self.right_image.copy()
            timestamp = self.timestamp
            frame_id = self.frame_id

        # RGB変換（モデル用）
        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

        # tensor化
        left_torch = torch.from_numpy(left_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        right_torch = torch.from_numpy(right_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        left_torch = left_torch.to(self.device)
        right_torch = right_torch.to(self.device)

        self.get_logger().info('Running stereo matching...')

        # 推論
        with torch.no_grad():
            pred_disp, _, _, _, _ = run_stereo_matching(
                self.model, left_torch, right_torch, self.device
            )

        disp = pred_disp.squeeze().cpu().numpy()

        self.get_logger().info(f'disp min/max: {disp.min():.2f}, {disp.max():.2f}')

        # 点群生成（RGB付き）
        pointcloud = self.disparity_to_pointcloud(disp, left)

        # メッセージ化
        pc2_msg = self.create_pointcloud2_msg(pointcloud, timestamp, frame_id)

        self.pointcloud_pub.publish(pc2_msg)
        self.get_logger().info(f'Published: {len(pointcloud)} points')

    def disparity_to_pointcloud(self, disp, left_img):
        height, width = disp.shape
        pointcloud = []

        fx = self.calib['fx']
        fy = self.calib['fy']
        cx = self.calib['cx']
        cy = self.calib['cy']
        baseline = self.calib['baseline']

        step = 8

        for y in range(0, height, step):
            for x in range(0, width, step):
                d = disp[y, x]

                if d <= 0 or not np.isfinite(d):
                    continue

                Z = (baseline * fx) / d
                if not (0 < Z < 50):
                    continue

                X = (x - cx) * Z / fx
                Y = (y - cy) * Z / fy

                # BGR → RGB
                b, g, r = left_img[y, x]

                pointcloud.append([X, Y, Z, r, g, b])

        return pointcloud

    def create_pointcloud2_msg(self, pointcloud, timestamp, frame_id):
        msg = PointCloud2()
        msg.header = Header()
        msg.header.stamp = timestamp
        msg.header.frame_id = frame_id

        if len(pointcloud) == 0:
            msg.height = 0
            msg.width = 0
            msg.data = b''
            return msg

        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]

        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * len(pointcloud)
        msg.height = 1
        msg.width = len(pointcloud)

        def rgb_to_float(r, g, b):
            rgb = (int(r) << 16) | (int(g) << 8) | int(b)
            return np.frombuffer(np.uint32(rgb).tobytes(), dtype=np.float32)[0]

        msg.data = b''.join([
            pack('ffff', p[0], p[1], p[2], rgb_to_float(p[3], p[4], p[5]))
            for p in pointcloud
        ])

        return msg


def main():
    rclpy.init()
    node = PointCloudViewer()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()