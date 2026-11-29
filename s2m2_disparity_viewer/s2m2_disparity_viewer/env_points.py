#!/usr/bin/env python3

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, PointCloud2, PointField


# 視差画像から果実マスク外の点（枝葉などの障害物）を点群にして publish する。
# header.stamp は元の視差画像のものをそのまま使い、/fruit_center と組を揃えられるようにする。
# 点群のフィールドは x, y, z, other_fruit。other_fruit は他の果実のマスク（/other_fruit_mask）に
# 入る点なら 1.0、それ以外（枝葉など）は 0.0。マスクが来ていなければ全て 0.0
# disparity_viewer が出す遮蔽マップ (/disparity_occ, 0 = 遮蔽) と信頼度マップ (/disparity_conf) で、
# 遮蔽された画素・視差の信頼度が低い画素を除く（除いた点は /env_points_rejected に出す）。
# 同じ stamp の遮蔽・信頼度マップが quality_wait 秒待っても来なければ、今まで通り全ての点を使う
class EnvPoints(Node):
    def __init__(self):
        super().__init__('env_points')

        self.declare_parameter('mask_topic', '/fruit_mask')
        # 収穫対象以外の果実のマスク（choose_harvest が出す）
        self.declare_parameter('other_mask_topic', '/other_fruit_mask')
        # 他の果実のマスクを膨張させる量 [px]（輪郭付近の点も果実として扱う）
        self.declare_parameter('other_mask_dilate_px', 3)
        self.declare_parameter('disparity_topic', '/disparity')
        self.declare_parameter('env_points_topic', '/env_points')
        self.declare_parameter('occ_topic', '/disparity_occ')
        self.declare_parameter('conf_topic', '/disparity_conf')
        self.declare_parameter('rejected_topic', '/env_points_rejected')
        # 遮蔽・信頼度による除外。しきい値は S2M2 の vis_utils と同じ (occ > 0.5 かつ conf > 0.1 を残す)。
        # 実データでは両マップともほぼ 0 か 1 に分かれ、しきい値を変えても結果はほとんど変わらない
        self.declare_parameter('use_quality_filter', True)
        self.declare_parameter('min_occ', 0.5)
        self.declare_parameter('min_conf', 0.1)
        # 視差画像と同じ stamp の遮蔽・信頼度マップを待つ時間 [s]。過ぎたら除外なしで出す
        self.declare_parameter('quality_wait', 0.5)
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
        other_mask_topic = self.get_parameter('other_mask_topic').value
        disparity_topic = self.get_parameter('disparity_topic').value
        env_points_topic = self.get_parameter('env_points_topic').value
        occ_topic = self.get_parameter('occ_topic').value
        conf_topic = self.get_parameter('conf_topic').value
        rejected_topic = self.get_parameter('rejected_topic').value
        self.use_quality_filter = bool(self.get_parameter('use_quality_filter').value)
        self.min_occ = float(self.get_parameter('min_occ').value)
        self.min_conf = float(self.get_parameter('min_conf').value)
        self.quality_wait = float(self.get_parameter('quality_wait').value)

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
        self.other_mask_dilate_px = int(self.get_parameter('other_mask_dilate_px').value)
        self.max_mask_age = float(self.get_parameter('max_mask_age').value)
        self.publish_on_mask = bool(self.get_parameter('publish_on_mask').value)

        self.bridge = CvBridge()
        self.latest_mask_msg = None
        self.latest_other_mask_msg = None
        # stamp (ns) -> Image。直近の数フレーム分だけ持つ
        self.occ_msgs = {}
        self.conf_msgs = {}
        # 遮蔽・信頼度マップ待ちの視差画像
        self.pending_disparity = None
        self.pending_since = None
        self.latest_disparity_msg = None

        self.publisher = self.create_publisher(PointCloud2, env_points_topic, 5)
        self.rejected_publisher = self.create_publisher(PointCloud2, rejected_topic, 5)
        self.create_subscription(Image, mask_topic, self.mask_callback, 10)
        self.create_subscription(Image, other_mask_topic, self.other_mask_callback, 10)
        self.create_subscription(Image, disparity_topic, self.disparity_callback, 10)
        if self.use_quality_filter:
            self.create_subscription(
                Image, occ_topic, lambda m: self.quality_callback(self.occ_msgs, m), 10)
            self.create_subscription(
                Image, conf_topic, lambda m: self.quality_callback(self.conf_msgs, m), 10)
            self.create_timer(0.1, self.check_pending)

        self.get_logger().info(
            f'EnvPoints initialized: mask={mask_topic}, disparity={disparity_topic}, '
            f'other_mask={other_mask_topic}, output={env_points_topic}, '
            f'publish_on_mask={self.publish_on_mask}, '
            + (f'quality filter: occ > {self.min_occ}, conf > {self.min_conf} '
               f'({occ_topic}, {conf_topic}, rejected -> {rejected_topic})'
               if self.use_quality_filter else 'quality filter: off')
        )

    def mask_callback(self, msg):
        self.latest_mask_msg = msg
        if self.publish_on_mask and self.latest_disparity_msg is not None:
            self.process(self.latest_disparity_msg)

    def other_mask_callback(self, msg):
        self.latest_other_mask_msg = msg
        # 対象のマスクより後に届いたときは、同じ stamp の点群をラベル付きで出し直す
        # （bottom_insert は同じ stamp なら新しい方の点群を使う）
        if (
            self.publish_on_mask
            and self.latest_disparity_msg is not None
            and self.latest_mask_msg is not None
            and self.latest_mask_msg.header.stamp == msg.header.stamp
        ):
            self.process(self.latest_disparity_msg)

    def disparity_callback(self, msg):
        self.latest_disparity_msg = msg
        if self.use_quality_filter and self.quality_for(msg) is None:
            # 遮蔽・信頼度マップが後から届くことがあるので少し待つ
            self.pending_disparity = msg
            self.pending_since = self.get_clock().now()
            return
        self.pending_disparity = None
        self.process(msg)

    @staticmethod
    def stamp_ns(msg):
        return rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds

    def quality_callback(self, store, msg):
        store[self.stamp_ns(msg)] = msg
        while len(store) > 5:
            del store[min(store)]
        pending = self.pending_disparity
        if pending is not None and self.quality_for(pending) is not None:
            self.pending_disparity = None
            self.process(pending)

    def check_pending(self):
        pending = self.pending_disparity
        if pending is None:
            return
        waited = (self.get_clock().now() - self.pending_since).nanoseconds * 1e-9
        if waited >= self.quality_wait:
            self.get_logger().warn(
                'No occlusion/confidence map for this disparity: publishing without the quality '
                'filter (is disparity_viewer publishing /disparity_occ and /disparity_conf?)',
                throttle_duration_sec=10.0,
            )
            self.pending_disparity = None
            self.process(pending)

    def quality_for(self, disparity_msg):
        # 視差画像と同じ stamp の (occ, conf) 画像。なければ None
        key = self.stamp_ns(disparity_msg)
        occ = self.occ_msgs.get(key)
        conf = self.conf_msgs.get(key)
        if occ is None or conf is None:
            return None
        return occ, conf

    def quality_valid(self, shape, disparity_msg):
        # 遮蔽されておらず信頼度が十分な画素を True とする bool 画像。使えなければ None
        if not self.use_quality_filter:
            return None
        quality = self.quality_for(disparity_msg)
        if quality is None:
            return None
        try:
            occ, conf = (
                np.asarray(self.bridge.imgmsg_to_cv2(m, desired_encoding='passthrough'), np.float32)
                for m in quality
            )
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return None
        if occ.shape != shape or conf.shape != shape:
            self.get_logger().warn(
                f'Occlusion/confidence size {occ.shape}/{conf.shape} differs from disparity {shape}',
                throttle_duration_sec=10.0,
            )
            return None
        return (occ > self.min_occ) & (conf > self.min_conf)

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
        ys = ys[depth_valid]
        xs = xs[depth_valid]
        u = xs.astype(np.float32) * s
        v = ys.astype(np.float32) * s
        z = z[depth_valid].astype(np.float32)

        other = self.other_fruit_mask(disparity.shape)
        if other is not None:
            label = other[::s, ::s][ys, xs].astype(np.float32)
        else:
            label = np.zeros_like(z)

        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        points = np.column_stack((x, y, z, label)).astype(np.float32)

        good = self.quality_valid(disparity.shape, msg)
        if good is not None:
            keep = good[::s, ::s][ys, xs]
            rejected = points[~keep]
            points = points[keep]
            self.rejected_publisher.publish(self.create_pointcloud_msg(rejected, msg.header))
            total = len(points) + len(rejected)
            self.get_logger().info(
                f'env points: {len(points)} kept, {len(rejected)} rejected by occlusion/confidence '
                f'({100.0 * len(rejected) / max(total, 1):.0f}%)',
                throttle_duration_sec=5.0,
            )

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

    def other_fruit_mask(self, shape):
        # 他の果実のマスク（膨張後）を bool で返す。対象のマスクと stamp が揃っていなければ None
        other_msg = self.latest_other_mask_msg
        if other_msg is None or self.latest_mask_msg is None:
            return None
        if other_msg.header.stamp != self.latest_mask_msg.header.stamp:
            return None
        try:
            mask = self.bridge.imgmsg_to_cv2(other_msg, desired_encoding='mono8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return None
        if mask.shape != shape:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        if self.other_mask_dilate_px > 0:
            k = 2 * self.other_mask_dilate_px + 1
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
            PointField(name='other_fruit', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 16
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
