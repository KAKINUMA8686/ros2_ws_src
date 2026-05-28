#!/usr/bin/env python3

import os
import sys
import cv2
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from struct import pack

SCRIPT_DIR = os.path.dirname(__file__)
WS_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, '..', '..', '..')
)

S2M2_PATH = os.path.join(
    WS_ROOT,
    'external',
    's2m2'
)
if os.path.exists(os.path.join(S2M2_PATH, 'src')):
    sys.path.insert(0, os.path.join(S2M2_PATH, 'src'))

from s2m2.core.utils.model_utils import load_model, run_stereo_matching


class CombinedFitter(Node):
    def __init__(self):
        super().__init__('combined_fitter')

        self.left_topic = self.declare_parameter('left_image_topic', '/zed/zed_node/left/color/rect/image').value
        self.right_topic = self.declare_parameter('right_image_topic', '/zed/zed_node/right/color/rect/image').value
        self.model_type = self.declare_parameter('model_type', 'S').value
        self.use_cuda = self.declare_parameter('use_cuda', True).value

        weights_subdir = self.declare_parameter('weights_subdir', 'weights/pretrain_weights').value
        weights_path = os.path.join(S2M2_PATH, weights_subdir)

        self.device = torch.device('cuda:0' if self.use_cuda and torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')

        self.model = load_model(weights_path, self.model_type, True, 3, self.device)
        self.model.eval()

        self.bridge = CvBridge()

        # Camera parameters (from original C++ code)
        self.fx = 1397.19
        self.fy = 1397.94
        self.cx = 1081.38
        self.cy = 612.923
        self.baseline = 62.9944 / 1000.0

        self.pointcloud_topic = self.declare_parameter('pointcloud_topic', '/sphere_pointcloud').value
        self.pointcloud_pub = self.create_publisher(PointCloud2, self.pointcloud_topic, 10)

        self.left_image = None
        self.right_image = None
        self.left_header = None

        # Selection variables
        self.selection_center = None
        self.selection_radius = 0
        self.selecting = False
        self.selection_done = False

        # Sphere fitting results
        self.sphere_center = None
        self.sphere_radius = 0.0

        left_sub = Subscriber(self, Image, self.left_topic)
        right_sub = Subscriber(self, Image, self.right_topic)
        sync = ApproximateTimeSynchronizer([left_sub, right_sub], 10, 0.1)
        sync.registerCallback(self.stereo_callback)

        cv2.namedWindow('Stereo Left', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Stereo Left', 1280, 720)
        cv2.setMouseCallback('Stereo Left', self.mouse_callback, self)

        self.get_logger().info('Combined fitter node ready')

    def stereo_callback(self, left_msg, right_msg):
        try:
            left_bgr = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='bgr8')
            right_bgr = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return

        self.left_image = left_bgr
        self.right_image = right_bgr
        self.left_header = left_msg.header

        display = left_bgr.copy()
        self.render_preview(display)

        cv2.imshow('Stereo Left', display)
        cv2.waitKey(1)

        if self.selection_done:
            self.compute_sphere()
            self.selection_done = False

    def mouse_callback(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selection_center = (x, y)
            self.selection_radius = 0
            self.selecting = True
            self.selection_done = False
            self.get_logger().info(f'Selection started at ({x}, {y})')
        elif event == cv2.EVENT_MOUSEMOVE and self.selecting:
            dx = x - self.selection_center[0]
            dy = y - self.selection_center[1]
            self.selection_radius = int(np.hypot(dx, dy))
        elif event == cv2.EVENT_LBUTTONUP and self.selecting:
            dx = x - self.selection_center[0]
            dy = y - self.selection_center[1]
            self.selection_radius = int(np.hypot(dx, dy))
            self.selecting = False
            if self.selection_radius > 5:
                self.selection_done = True
                self.get_logger().info(
                    f'Selection finished at center=({self.selection_center[0]}, {self.selection_center[1]}) '
                    f'radius={self.selection_radius}')
            else:
                self.get_logger().info('Selection too small, ignored')

    def render_preview(self, image):
        if self.selection_center is not None and self.selection_radius > 0:
            cv2.circle(image, self.selection_center, self.selection_radius, (0, 255, 0), 2)
            if self.selecting:
                cv2.putText(image, 'Drawing selection...', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if self.sphere_center is not None:
            cv2.putText(image, f'Sphere center: ({self.sphere_center[0]:.3f}, {self.sphere_center[1]:.3f}, {self.sphere_center[2]:.3f}) m',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(image, f'Radius: {self.sphere_radius:.3f} m', (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    def compute_sphere(self):
        if self.left_image is None or self.right_image is None:
            return

        # Compute disparity using S2M2
        disp = self.compute_disparity(self.left_image, self.right_image)
        if disp is None:
            return

        # Extract points in the selected region
        pointcloud = []
        center = self.selection_center
        radius = self.selection_radius

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                px = center[0] + dx
                py = center[1] + dy
                if px < 0 or py < 0 or px >= disp.shape[1] or py >= disp.shape[0]:
                    continue
                if dx * dx + dy * dy > radius * radius:
                    continue
                d = disp[py, px]
                if d <= 0.0 or not np.isfinite(d):
                    continue
                Z = self.baseline * self.fx / d
                X = (px - self.cx) * Z / self.fx
                Y = (py - self.cy) * Z / self.fy
                b, g, r = self.left_image[py, px]
                pointcloud.append([X, Y, Z, int(r), int(g), int(b)])

        if len(pointcloud) < 8:
            self.get_logger().warn('Not enough valid points')
            return

        points = np.array([p[:3] for p in pointcloud], dtype=np.float64)

        # Preprocess the pointcloud to filter noise before fitting
        filtered_pointcloud = self.filter_pointcloud(pointcloud)
        if len(filtered_pointcloud) < 8:
            self.get_logger().warn('Not enough valid points after filtering')
            return

        filtered_points = np.array([p[:3] for p in filtered_pointcloud], dtype=np.float64)

        # Fit sphere
        self.fit_sphere(filtered_points)
        self.publish_pointcloud(filtered_pointcloud)

    def filter_pointcloud(self, pointcloud):
        if len(pointcloud) == 0:
            return pointcloud

        pts = np.array([p[:3] for p in pointcloud], dtype=np.float64)
        centroid = np.mean(pts, axis=0)
        dists = np.linalg.norm(pts - centroid, axis=1)
        median_dist = np.median(dists)
        mad = np.median(np.abs(dists - median_dist))

        if mad <= 1e-6:
            threshold = median_dist + 0.02
        else:
            threshold = median_dist + 2.0 * mad

        filtered = [pointcloud[i] for i, d in enumerate(dists) if d <= threshold]
        self.get_logger().info(
            f'Pointcloud filtering: kept {len(filtered)} / {len(pointcloud)} points '
            f'(threshold={threshold:.3f} m)'
        )
        return filtered

    def compute_disparity(self, left_bgr, right_bgr):
        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)

        left_torch = torch.from_numpy(left_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        right_torch = torch.from_numpy(right_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        left_torch = left_torch.to(self.device)
        right_torch = right_torch.to(self.device)

        with torch.no_grad():
            pred_disp, _, _, _, _ = run_stereo_matching(self.model, left_torch, right_torch, self.device)

        disp = pred_disp.squeeze().cpu().numpy().astype(np.float32)
        return disp

    def publish_pointcloud(self, pointcloud):
        header = Header()
        if self.left_header is not None:
            header.stamp = self.left_header.stamp
            header.frame_id = self.left_header.frame_id
        else:
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = ''

        pc2_msg = PointCloud2()
        pc2_msg.header = header

        if len(pointcloud) == 0:
            pc2_msg.height = 0
            pc2_msg.width = 0
            pc2_msg.is_dense = False
            pc2_msg.is_bigendian = False
            pc2_msg.point_step = 0
            pc2_msg.row_step = 0
            pc2_msg.data = b''
            self.pointcloud_pub.publish(pc2_msg)
            return

        pc2_msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        pc2_msg.is_bigendian = False
        pc2_msg.point_step = 16
        pc2_msg.row_step = pc2_msg.point_step * len(pointcloud)
        pc2_msg.height = 1
        pc2_msg.width = len(pointcloud)
        pc2_msg.is_dense = False

        def rgb_to_float(r, g, b):
            rgb = (int(r) << 16) | (int(g) << 8) | int(b)
            return np.frombuffer(np.uint32(rgb).tobytes(), dtype=np.float32)[0]

        pc2_msg.data = b''.join([
            pack('ffff', p[0], p[1], p[2], rgb_to_float(p[3], p[4], p[5]))
            for p in pointcloud
        ])

        self.pointcloud_pub.publish(pc2_msg)
        self.get_logger().info(f'Published pointcloud with {len(pointcloud)} points')

    def fit_sphere(self, points):
        # Algebraic sphere fitting using linear least squares:
        # x^2 + y^2 + z^2 - 2*c_x*x - 2*c_y*y - 2*c_z*z + c0 = 0
        # Solve for [c_x, c_y, c_z, c0] using A @ params = f.
        A = np.column_stack((2 * points, np.ones(points.shape[0], dtype=np.float64)))
        f = np.sum(points * points, axis=1)

        try:
            params, residuals, rank, s = np.linalg.lstsq(A, f, rcond=None)
        except np.linalg.LinAlgError as e:
            self.get_logger().warn(f'Sphere fitting failed: {e}')
            self.sphere_center = None
            self.sphere_radius = 0.0
            return

        cx, cy, cz, c0 = params
        radius_sq = cx * cx + cy * cy + cz * cz + c0

        if radius_sq <= 0 or not np.isfinite(radius_sq):
            self.get_logger().warn('Sphere fitting failed: invalid radius')
            self.sphere_center = None
            self.sphere_radius = 0.0
            return

        self.sphere_center = np.array([cx, cy, cz], dtype=np.float64)
        self.sphere_radius = float(np.sqrt(radius_sq))
        self.get_logger().info(
            f'Sphere found: center=({self.sphere_center[0]:.4f}, {self.sphere_center[1]:.4f}, {self.sphere_center[2]:.4f}) '
            f'radius={self.sphere_radius:.4f} m')


def main(args=None):
    rclpy.init(args=args)
    node = CombinedFitter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()