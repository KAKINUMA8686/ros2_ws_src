#!/usr/bin/env python3

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, PointCloud2, PointField


# 視差画像から果実マスク外の点（枝葉などの障害物）を点群にして publish する。
# header.stamp は元の視差画像のものをそのまま使い、/fruit_center と組を揃えられるようにする
class EnvPoints(Node):
    def __init__(self):
        super().__init__('env_points')

        self.declare_parameter('mask_topic', '/fruit_mask')
        self.declare_parameter('disparity_topic', '/disparity')
        self.declare_parameter('env_points_topic', '/env_points')
        self.declare_parameter('camera_frame', 'camera_link')
        # カメラ内部パラメータは config/zed_camera.yaml から与える（既定値なし）
        for name in ('fx', 'fy', 'cx', 'cy', 'baseline'):
            self.declare_parameter(name, Parameter.Type.DOUBLE)
        self.declare_parameter('min_depth', 0.05)
        self.declare_parameter('max_depth', 1.0)
        # 画素の間引き間隔 [px]
        self.declare_parameter('pixel_stride', 4)
        # 果実の輪郭付近の点を障害物に含めないよう、マスクを膨張させる量 [px]
        self.declare_parameter('mask_dilate_px', 15)
        # マスクがこれより古い視差画像に対しては使わない [s]
        self.declare_parameter('max_mask_age', 1.0)
        # マスクが単発で来る場合（choose_bottom）用。true なら、マスク受信前は publish せず、
        # マスク受信時に最新の視差画像で点群を出し直す。以降は max_mask_age に関係なく最新のマスクを使う
        # （fruit_depth_direction がそのマスクと組にする視差画像と同じ stamp の点群を必ず出すため）
        self.declare_parameter('publish_on_mask', False)

        mask_topic = self.get_parameter('mask_topic').value
        disparity_topic = self.get_parameter('disparity_topic').value
        env_points_topic = self.get_parameter('env_points_topic').value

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
        self.pixel_stride = max(1, int(self.get_parameter('pixel_stride').value))
        self.mask_dilate_px = int(self.get_parameter('mask_dilate_px').value)
        self.max_mask_age = float(self.get_parameter('max_mask_age').value)
        self.publish_on_mask = bool(self.get_parameter('publish_on_mask').value)

        self.bridge = CvBridge()
        self.latest_mask_msg = None
        self.latest_disparity_msg = None

        self.publisher = self.create_publisher(PointCloud2, env_points_topic, 5)
        self.create_subscription(Image, mask_topic, self.mask_callback, 10)
        self.create_subscription(Image, disparity_topic, self.disparity_callback, 10)

        self.get_logger().info(
            f'EnvPoints initialized: mask={mask_topic}, disparity={disparity_topic}, '
            f'output={env_points_topic}, publish_on_mask={self.publish_on_mask}'
        )

    def mask_callback(self, msg):
        self.latest_mask_msg = msg
        if self.publish_on_mask and self.latest_disparity_msg is not None:
            self.process(self.latest_disparity_msg)

    def disparity_callback(self, msg):
        self.latest_disparity_msg = msg
        self.process(msg)

    def process(self, msg):
        try:
            disparity = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return
        disparity = np.asarray(disparity, dtype=np.float32)
        if disparity.ndim == 3:
            disparity = disparity[:, :, 0]
        if disparity.size == 0:
            return

        fruit = self.fruit_mask(disparity.shape, msg)
        if fruit is None and self.publish_on_mask:
            return

        s = self.pixel_stride
        disp = disparity[::s, ::s]
        valid = np.isfinite(disp) & (disp > 0.0)
        if fruit is not None:
            valid &= ~fruit[::s, ::s]

        ys, xs = np.where(valid)
        z = (self.fx * self.baseline) / disp[ys, xs]
        depth_valid = np.isfinite(z) & (z >= self.min_depth) & (z <= self.max_depth)
        u = xs[depth_valid].astype(np.float32) * s
        v = ys[depth_valid].astype(np.float32) * s
        z = z[depth_valid].astype(np.float32)

        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        points = np.column_stack((x, y, z)).astype(np.float32)

        self.publisher.publish(self.create_pointcloud_msg(points, msg.header))

    def fruit_mask(self, shape, disparity_msg):
        # 果実マスク（膨張後）を bool で返す。使えるマスクがなければ None
        if self.latest_mask_msg is None:
            if not self.publish_on_mask:
                self.get_logger().warn('No fruit mask yet: publishing all points', once=True)
            return None
        age = (
            rclpy.time.Time.from_msg(disparity_msg.header.stamp)
            - rclpy.time.Time.from_msg(self.latest_mask_msg.header.stamp)
        ).nanoseconds * 1e-9
        if not self.publish_on_mask and abs(age) > self.max_mask_age:
            return None

        try:
            mask = self.bridge.imgmsg_to_cv2(self.latest_mask_msg, desired_encoding='mono8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return None
        if mask.shape != shape:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        if self.mask_dilate_px > 0:
            k = 2 * self.mask_dilate_px + 1
            mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        return mask > 0

    def create_pointcloud_msg(self, points, source_header):
        msg = PointCloud2()
        msg.header.stamp = source_header.stamp
        msg.header.frame_id = self.camera_frame
        msg.height = 1
        msg.width = int(points.shape[0])
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = points.tobytes()
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = EnvPoints()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
