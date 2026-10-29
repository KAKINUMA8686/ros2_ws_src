#!/usr/bin/env python3

from struct import pack

import cv2
import numpy as np
import open3d as o3d
from std_msgs.msg import Bool

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from sensor_msgs.msg import Image, PointCloud2, PointField
from visualization_msgs.msg import Marker

from fruit_msgs.msg import FruitBottomArray


class FruitDepthDirection(Node):
    def __init__(self):
        super().__init__('fruit_depth_direction')

        self.declare_parameter('mask_topic', '/fruit_mask')
        self.declare_parameter('disparity_topic', '/disparity')
        self.declare_parameter('bottom_topic', '/fruit_bottom')
        self.declare_parameter('center_topic', '/fruit_center')
        self.declare_parameter('direction_topic', '/fruit_direction')
        self.declare_parameter('direction_valid_topic', '/fruit_direction/valid')
        self.declare_parameter('camera_frame', 'camera_link')
        # カメラ内部パラメータは config/zed_camera.yaml から与える（既定値なし）
        for name in ('fx', 'fy', 'cx', 'cy', 'baseline'):
            self.declare_parameter(name, Parameter.Type.DOUBLE)
        self.declare_parameter('min_depth', 0.05)
        self.declare_parameter('max_depth', 10.0)
        self.declare_parameter('max_radius', 0.1)
        self.declare_parameter('min_points', 8)
        self.declare_parameter('max_fit_points', 8000)
        # bbox 内に含まれるマスク画素の割合がこれ未満の検出は対応付けない
        self.declare_parameter('min_mask_overlap', 0.5)
        # ---- RViz debug publishers ----
        self.declare_parameter('publish_debug_rviz', True)
        self.declare_parameter('debug_pointcloud_topic', '/fruit_depth/debug_points')
        self.declare_parameter('debug_sphere_topic', '/fruit_depth/debug_sphere')
        self.declare_parameter('debug_arrow_topic', '/fruit_depth/debug_arrow')

        mask_topic = self.get_parameter('mask_topic').value
        disparity_topic = self.get_parameter('disparity_topic').value
        bottom_topic = self.get_parameter('bottom_topic').value
        center_topic = self.get_parameter('center_topic').value
        direction_topic = self.get_parameter('direction_topic').value
        direction_valid_topic = self.get_parameter('direction_valid_topic').value
        debug_pointcloud_topic = self.get_parameter('debug_pointcloud_topic').value
        debug_sphere_topic = self.get_parameter('debug_sphere_topic').value
        debug_arrow_topic = self.get_parameter('debug_arrow_topic').value

        self.camera_frame = self.get_parameter('camera_frame').value
        try:
            self.fx = float(self.get_parameter('fx').value)
            self.fy = float(self.get_parameter('fy').value)
            self.cx = float(self.get_parameter('cx').value)
            self.cy = float(self.get_parameter('cy').value)
            self.baseline = float(self.get_parameter('baseline').value) / 1000.0
        except Exception as e:
            raise RuntimeError(
                'Camera intrinsics (fx, fy, cx, cy, baseline) are not set. '
                'Pass config/zed_camera.yaml as a parameter file.'
            ) from e
        self.min_depth = float(self.get_parameter('min_depth').value)
        self.max_depth = float(self.get_parameter('max_depth').value)
        self.max_radius = float(self.get_parameter('max_radius').value)
        self.min_points = int(self.get_parameter('min_points').value)
        self.max_fit_points = int(self.get_parameter('max_fit_points').value)
        self.min_mask_overlap = float(self.get_parameter('min_mask_overlap').value)
        # ---- RViz debug publishers ----
        self.publish_debug_rviz = bool(self.get_parameter('publish_debug_rviz').value)

        self.bridge = CvBridge()
        self.latest_mask_msg = None
        self.latest_disparity_msg = None
        self.latest_bottom_msg = None

        self.center_publisher = self.create_publisher(PointStamped, center_topic, 1)
        self.direction_publisher = self.create_publisher(PoseStamped, direction_topic, 1)
        self.direction_valid_publisher = self.create_publisher(Bool, direction_valid_topic, 1)
        # ---- RViz debug publishers ----
        if self.publish_debug_rviz:
            self.debug_pointcloud_publisher = self.create_publisher(
                PointCloud2,
                debug_pointcloud_topic,
                1
            )
            self.debug_sphere_publisher = self.create_publisher(
                Marker,
                debug_sphere_topic,
                1
            )
            self.debug_arrow_publisher = self.create_publisher(
                Marker,
                debug_arrow_topic,
                1
            )
        else:
            self.debug_pointcloud_publisher = None
            self.debug_sphere_publisher = None
            self.debug_arrow_publisher = None

        self.create_subscription(
            Image,
            mask_topic,
            self.mask_callback,
            10
        )
        self.create_subscription(
            Image,
            disparity_topic,
            self.disparity_callback,
            10
        )
        self.create_subscription(
            FruitBottomArray,
            bottom_topic,
            self.bottom_callback,
            10
        )

        self.get_logger().info(
            f'FruitDepthDirection initialized: mask={mask_topic}, disparity={disparity_topic}, '
            f'bottom={bottom_topic}, center={center_topic}, direction={direction_topic}'
        )

    def mask_callback(self, msg):
        self.latest_mask_msg = msg
        self.try_process_latest()

    def disparity_callback(self, msg):
        self.latest_disparity_msg = msg
        self.try_process_latest()

    def bottom_callback(self, msg):
        self.latest_bottom_msg = msg
        self.try_process_latest()

    def try_process_latest(self):
        # 同期は未実装: 3つ揃った時点の最新同士で処理する
        if (
            self.latest_mask_msg is None
            or self.latest_disparity_msg is None
            or self.latest_bottom_msg is None
        ):
            self.get_logger().info(
                f'waiting: mask={self.latest_mask_msg is not None}, '
                f'disparity={self.latest_disparity_msg is not None}, '
                f'bottom={self.latest_bottom_msg is not None}'
            )
            return

        mask_msg = self.latest_mask_msg
        disparity_msg = self.latest_disparity_msg
        bottom_msg = self.latest_bottom_msg
        self.latest_mask_msg = None
        self.latest_disparity_msg = None
        self.latest_bottom_msg = None

        self.process(mask_msg, disparity_msg, bottom_msg)

    def process(self, mask_msg, disparity_msg, bottom_msg):
        try:
            mask = self.bridge.imgmsg_to_cv2(mask_msg, desired_encoding='mono8')
            disparity = self.bridge.imgmsg_to_cv2(
                disparity_msg,
                desired_encoding='passthrough'
            )
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            self.publish_direction_valid(False)
            return

        if mask is None or disparity is None or mask.size == 0 or disparity.size == 0:
            self.get_logger().warn('Received empty mask or disparity')
            self.publish_direction_valid(False)
            return

        disparity = np.asarray(disparity, dtype=np.float32)
        if disparity.ndim == 3:
            disparity = disparity[:, :, 0]

        if mask.shape != disparity.shape:
            mask = cv2.resize(
                mask,
                (disparity.shape[1], disparity.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        # ---- 1. 球近似 ----
        center, radius, fit_points = self.compute_sphere_from_mask_disparity(
            mask,
            disparity
        )
        if center is None:
            self.publish_direction_valid(False)
            return
        if radius > self.max_radius:
            self.get_logger().warn(f'Skip publishing: radius too large ({radius:.4f} m)')
            self.publish_direction_valid(False)
            return

        header = disparity_msg.header
        self.publish_center(center, header)
        if self.publish_debug_rviz:
            self.publish_rviz_debug(fit_points, center, radius, header)

        self.get_logger().info(
            f'Published fruit center in camera frame: '
            f'x={center[0]:.4f}, y={center[1]:.4f}, z={center[2]:.4f} m, '
            f'radius={radius:.4f} m, points={fit_points.shape[0]}'
        )

        # ---- 2. 花落ち部の対応付け ----
        bottom = self.select_bottom(mask, bottom_msg)
        if bottom is None:
            self.get_logger().warn('No bottom associated with the fruit mask')
            self.publish_direction_valid(False)
            return
        if not bottom.visible:
            self.get_logger().info(
                f'Bottom not visible (keypoint_conf={bottom.keypoint_conf:.2f}): direction invalid'
            )
            self.publish_direction_valid(False)
            return

        # ---- 3. 花落ち部の3D化（視線と球の交点）----
        bottom_point = self.intersect_ray_sphere(bottom.u, bottom.v, center, radius)
        direction = bottom_point - center
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            self.get_logger().warn('Degenerate direction vector')
            self.publish_direction_valid(False)
            return
        direction /= norm

        # ---- 4. 方向ベクトルのパブリッシュ ----
        self.publish_direction(center, direction, header)
        self.publish_direction_valid(True)
        if self.publish_debug_rviz:
            self.debug_arrow_publisher.publish(
                self.create_debug_arrow_marker(center, bottom_point, radius, header)
            )

        self.get_logger().info(
            f'Published fruit direction: '
            f'bottom=({bottom.u:.1f}, {bottom.v:.1f}) px, '
            f'v=({direction[0]:.3f}, {direction[1]:.3f}, {direction[2]:.3f})'
        )

    def select_bottom(self, mask, bottom_msg):
        # マスク画素を最も多く含む bbox の検出を、その果実の花落ち部とみなす
        mask_bin = mask > 0
        mask_area = int(np.count_nonzero(mask_bin))
        if mask_area == 0 or len(bottom_msg.bottoms) == 0:
            return None

        h, w = mask.shape[:2]
        best = None
        best_overlap = 0.0
        for b in bottom_msg.bottoms:
            x1 = int(np.clip(np.floor(b.x1), 0, w))
            y1 = int(np.clip(np.floor(b.y1), 0, h))
            x2 = int(np.clip(np.ceil(b.x2), 0, w))
            y2 = int(np.clip(np.ceil(b.y2), 0, h))
            if x2 <= x1 or y2 <= y1:
                continue
            overlap = np.count_nonzero(mask_bin[y1:y2, x1:x2]) / mask_area
            if overlap > best_overlap:
                best_overlap = overlap
                best = b

        if best is None or best_overlap < self.min_mask_overlap:
            self.get_logger().warn(f'Best bbox/mask overlap too small ({best_overlap:.2f})')
            return None
        return best

    def intersect_ray_sphere(self, u, v, center, radius):
        # 画素 (u, v) を通る視線 p = t * d と球 |p - C| = r の手前側の交点
        d = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        d /= np.linalg.norm(d)

        dc = float(np.dot(d, center))
        disc = dc * dc - (float(np.dot(center, center)) - radius * radius)
        if disc >= 0.0:
            t = dc - np.sqrt(disc)
            return t * d

        # 視線が球に当たらない場合は、視線に最も近い球面上の点で代用
        closest = dc * d
        offset = closest - center
        return center + radius * offset / np.linalg.norm(offset)

    def compute_sphere_from_mask_disparity(self, mask, disparity):
        mask_bin = mask > 0
        valid = (
            mask_bin
            & np.isfinite(disparity)
            & (disparity > 0.0)
        )

        if np.count_nonzero(mask_bin) < self.min_points:
            self.get_logger().warn('Mask has too few pixels for sphere fitting')
            return None, np.nan, np.empty((0, 3), dtype=np.float64)

        if np.count_nonzero(valid) < self.min_points:
            self.get_logger().warn('No valid disparity in mask region')
            return None, np.nan, np.empty((0, 3), dtype=np.float64)

        ys, xs = np.where(valid)
        d = disparity[ys, xs]
        z = (self.fx * self.baseline) / d
        depth_valid = np.isfinite(z) & (z >= self.min_depth) & (z <= self.max_depth)

        xs = xs[depth_valid].astype(np.float64)
        ys = ys[depth_valid].astype(np.float64)
        z = z[depth_valid].astype(np.float64)

        if z.size < self.min_points:
            self.get_logger().warn('Not enough depth-valid points in mask region')
            return None, np.nan, np.empty((0, 3), dtype=np.float64)

        x = (xs - self.cx) * z / self.fx
        y = (ys - self.cy) * z / self.fy
        points = np.column_stack((x, y, z))

        if self.max_fit_points > 0 and points.shape[0] > self.max_fit_points:
            idx = np.linspace(0, points.shape[0] - 1, self.max_fit_points).astype(np.int64)
            points = points[idx]

        points = self.filter_points(points)
        if points.shape[0] < self.min_points:
            self.get_logger().warn('Not enough valid points after filtering')
            return None, np.nan, points

        center, radius, _ = self.fit_sphere_ransac(points)
        if center is None or not np.isfinite(radius):
            self.get_logger().warn('Sphere fitting failed')
            return None, np.nan, points

        return center, radius, points

    def filter_points(self, points):
        if points.shape[0] == 0:
            return points

        # ------------------------
        # Z filtering
        # ------------------------
        z = points[:, 2]
        mask = np.isfinite(z) & (z > 0.05) & (z < 10.0)
        points = points[mask]

        if points.shape[0] < 12:
            return points

        # ------------------------
        # Statistical Outlier Removal
        # ------------------------
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))

        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=2.0
        )

        points = np.asarray(pcd.points)

        if points.shape[0] < 12:
            return points

        # ------------------------
        # DBSCAN clustering
        # ------------------------
        labels = np.array(
            pcd.cluster_dbscan(
                eps=0.01,          # m単位です
                min_points=20,
                print_progress=False
            )
        )

        valid = labels >= 0
        if not np.any(valid):
            self.get_logger().warn("No valid cluster found.")
            return np.empty((0, 3))

        unique, counts = np.unique(labels[valid], return_counts=True)
        largest_cluster = unique[np.argmax(counts)]

        points = np.asarray(pcd.points)[labels == largest_cluster]

        self.get_logger().info(
            f"DBSCAN: {len(unique)} clusters, largest={points.shape[0]} points"
        )

        return points

    def fit_sphere(self, points):
        # x^2 + y^2 + z^2 - 2*cx*x - 2*cy*y - 2*cz*z + c0 = 0
        a = np.column_stack(
            (2.0 * points, np.ones(points.shape[0], dtype=np.float64))
        )
        b = np.sum(points * points, axis=1)

        try:
            params, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
        except np.linalg.LinAlgError as e:
            self.get_logger().warn(f'Sphere least-squares failed: {e}')
            return None, np.nan

        cx, cy, cz, c0 = params
        radius_sq = cx * cx + cy * cy + cz * cz + c0
        if radius_sq <= 0.0 or not np.isfinite(radius_sq):
            return None, np.nan

        center = np.array([cx, cy, cz], dtype=np.float64)
        radius = float(np.sqrt(radius_sq))
        return center, radius

    def fit_sphere_ransac(self, points, n_iterations=200, min_inliers=30):
        if points.shape[0] < 4:
            return None, np.nan, None

        centroid = np.mean(points, axis=0)
        radius_est = np.mean(np.linalg.norm(points - centroid, axis=1))
        threshold = max(0.02, 0.03 * radius_est)

        best_inliers = None
        best_count = 0
        best_score = np.inf

        for _ in range(n_iterations):
            idx = np.random.choice(points.shape[0], 4, replace=False)
            sample = points[idx]
            center, radius = self.fit_sphere(sample)
            if center is None or not np.isfinite(radius):
                continue

            residuals = np.abs(np.linalg.norm(points - center, axis=1) - radius)
            inliers = residuals <= threshold
            count = int(np.count_nonzero(inliers))
            if count < min_inliers:
                continue

            score = float(np.mean(residuals[inliers]))
            if count > best_count or (count == best_count and score < best_score):
                best_count = count
                best_score = score
                best_inliers = inliers

        if best_inliers is None:
            return None, np.nan, None

        inlier_points = points[best_inliers]
        center, radius = self.fit_sphere(inlier_points)
        if center is None or not np.isfinite(radius):
            return None, np.nan, None

        residuals = np.abs(np.linalg.norm(inlier_points - center, axis=1) - radius)
        inliers = residuals <= max(threshold, 0.02)
        final_inliers = np.where(best_inliers)[0][inliers]
        return center, radius, final_inliers

    @staticmethod
    def quaternion_from_z_axis(direction):
        # +Z 軸を direction に向ける最小回転 (x, y, z, w)
        z_axis = np.array([0.0, 0.0, 1.0])
        dot = float(np.dot(z_axis, direction))
        if dot < -1.0 + 1e-9:
            # 真逆: X 軸まわりに 180 度
            return np.array([1.0, 0.0, 0.0, 0.0])
        axis = np.cross(z_axis, direction)
        q = np.array([axis[0], axis[1], axis[2], 1.0 + dot])
        return q / np.linalg.norm(q)

    def publish_center(self, center, source_header):
        point_msg = PointStamped()
        point_msg.header.stamp = source_header.stamp
        point_msg.header.frame_id = self.camera_frame
        point_msg.point.x = float(center[0])
        point_msg.point.y = float(center[1])
        point_msg.point.z = float(center[2])
        self.center_publisher.publish(point_msg)

    def publish_direction(self, center, direction, source_header):
        # position = 果実中心, orientation = +Z 軸が「中心→花落ち部」を向く姿勢
        pose_msg = PoseStamped()
        pose_msg.header.stamp = source_header.stamp
        pose_msg.header.frame_id = self.camera_frame
        pose_msg.pose.position.x = float(center[0])
        pose_msg.pose.position.y = float(center[1])
        pose_msg.pose.position.z = float(center[2])
        q = self.quaternion_from_z_axis(direction)
        pose_msg.pose.orientation.x = float(q[0])
        pose_msg.pose.orientation.y = float(q[1])
        pose_msg.pose.orientation.z = float(q[2])
        pose_msg.pose.orientation.w = float(q[3])
        self.direction_publisher.publish(pose_msg)

    def publish_direction_valid(self, valid):
        self.direction_valid_publisher.publish(Bool(data=bool(valid)))

    # ---- RViz debug output ----
    def publish_rviz_debug(self, points, center, radius, source_header):
        if points.size > 0:
            self.debug_pointcloud_publisher.publish(
                self.create_debug_pointcloud_msg(points, source_header)
            )
        self.debug_sphere_publisher.publish(
            self.create_debug_sphere_marker(center, radius, source_header)
        )

    def create_debug_pointcloud_msg(self, points, source_header):
        msg = PointCloud2()
        msg.header.stamp = source_header.stamp
        msg.header.frame_id = self.camera_frame
        msg.height = 1
        msg.width = int(points.shape[0])
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = False

        rgb = np.frombuffer(np.uint32(0x00FFCC).tobytes(), dtype=np.float32)[0]
        msg.data = b''.join(
            pack('ffff', float(p[0]), float(p[1]), float(p[2]), float(rgb))
            for p in points
        )
        return msg

    def create_debug_sphere_marker(self, center, radius, source_header):
        marker = Marker()
        marker.header.stamp = source_header.stamp
        marker.header.frame_id = self.camera_frame
        marker.ns = 'fruit_depth_fit'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(center[0])
        marker.pose.position.y = float(center[1])
        marker.pose.position.z = float(center[2])
        marker.pose.orientation.w = 1.0
        diameter = float(radius * 2.0)
        marker.scale.x = diameter
        marker.scale.y = diameter
        marker.scale.z = diameter
        marker.color.r = 0.1
        marker.color.g = 1.0
        marker.color.b = 0.2
        marker.color.a = 0.35
        return marker

    def create_debug_arrow_marker(self, center, bottom_point, radius, source_header):
        marker = Marker()
        marker.header.stamp = source_header.stamp
        marker.header.frame_id = self.camera_frame
        marker.ns = 'fruit_direction'
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        # 中心 → 花落ち部（球面から少しはみ出す長さ）
        tip = center + 1.5 * (bottom_point - center)
        marker.points = [
            Point(x=float(center[0]), y=float(center[1]), z=float(center[2])),
            Point(x=float(tip[0]), y=float(tip[1]), z=float(tip[2])),
        ]
        marker.scale.x = 0.1 * radius  # shaft diameter
        marker.scale.y = 0.2 * radius  # head diameter
        marker.scale.z = 0.3 * radius  # head length
        marker.color.r = 1.0
        marker.color.g = 0.3
        marker.color.b = 0.1
        marker.color.a = 1.0
        return marker


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FruitDepthDirection()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
