#!/usr/bin/env python3

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge
from sensor_msgs.msg import Image


class ChooseCircle(Node):
    def __init__(self):
        super().__init__('choose_circle')

        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('mask_topic', '/fruit_mask')
        self.declare_parameter('window_name', 'Choose Circle Mask')

        left_topic = self.get_parameter('left_topic').value
        mask_topic = self.get_parameter('mask_topic').value
        self.window_name = self.get_parameter('window_name').value

        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_header = None

        self.circle_center = None
        self.circle_radius = 0
        self.drag_start = None
        self.drag_current = None
        self.dragging = False

        self.mask_publisher = self.create_publisher(Image, mask_topic, 1)
        self.create_subscription(Image, left_topic, self.image_callback, 10)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self.create_timer(1.0 / 30.0, self.render)

        self.get_logger().info(
            f'ChooseCircle ready: image={left_topic}, mask={mask_topic}'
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
        except Exception as e:
            self.get_logger().error(f'image_callback failed: {e}')

    def mouse_callback(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_current = (x, y)
            self.dragging = True
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.drag_current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.drag_current = (x, y)
            self.dragging = False
            self.set_circle_from_drag()
            self.publish_mask()

    def set_circle_from_drag(self):
        if self.drag_start is None or self.drag_current is None:
            return

        dx = self.drag_current[0] - self.drag_start[0]
        dy = self.drag_current[1] - self.drag_start[1]
        radius = int(round(np.hypot(dx, dy)))
        if radius < 3:
            self.get_logger().warn('Selected circle is too small')
            return

        self.circle_center = self.drag_start
        self.circle_radius = radius
        self.get_logger().info(
            f'Selected circle: center={self.circle_center}, radius={self.circle_radius}'
        )

    def make_mask(self):
        if self.latest_image is None:
            self.get_logger().warn('No image available for mask publishing')
            return None
        if self.circle_center is None or self.circle_radius <= 0:
            self.get_logger().warn('No circle selected')
            return None

        h, w = self.latest_image.shape[:2]
        cx, cy = self.circle_center
        if cx < 0 or cy < 0 or cx >= w or cy >= h:
            self.get_logger().warn('Selected circle center is outside the image')
            return None

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (int(cx), int(cy)), int(self.circle_radius), 255, -1)
        return mask

    def publish_mask(self):
        mask = self.make_mask()
        if mask is None:
            return

        mask_msg = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
        if self.latest_header is not None:
            mask_msg.header = self.latest_header

        self.mask_publisher.publish(mask_msg)
        self.get_logger().info(
            f'Published circle mask: pixels={int(np.count_nonzero(mask))}'
        )

    def render(self):
        if self.latest_image is None:
            return

        display = self.latest_image.copy()
        if self.circle_center is not None and self.circle_radius > 0:
            cv2.circle(
                display,
                self.circle_center,
                self.circle_radius,
                (0, 255, 0),
                2
            )

        if self.dragging and self.drag_start is not None and self.drag_current is not None:
            radius = int(round(np.hypot(
                self.drag_current[0] - self.drag_start[0],
                self.drag_current[1] - self.drag_start[1]
            )))
            cv2.circle(display, self.drag_start, radius, (0, 255, 255), 2)

        cv2.imshow(self.window_name, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            self.publish_mask()
        elif key == ord('c'):
            self.circle_center = None
            self.circle_radius = 0
        elif key == ord('q') or key == 27:
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ChooseCircle()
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
