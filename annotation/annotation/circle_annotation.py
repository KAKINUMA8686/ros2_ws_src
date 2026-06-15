#!/usr/bin/env python3

import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge
from sensor_msgs.msg import Image


class CircleAnnotation(Node):
    def __init__(self):
        super().__init__('circle_annotation')

        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('right_topic', '/zed/zed_node/right/color/rect/image')
        self.declare_parameter('window_name', 'Circle Annotation')
        self.declare_parameter(
            'save_dir',
            os.path.expanduser('~/workspace/ros2_ws/src/annotation/annotation_outputs')
        )
        left_topic = self.get_parameter('left_topic').value
        right_topic = self.get_parameter('right_topic').value
        self.window_name = self.get_parameter('window_name').value
        self.save_dir = os.path.abspath(self.get_parameter('save_dir').value)

        self.bridge = CvBridge()
        self.latest_left_image = None
        self.latest_right_image = None
        self.latest_left_header = None
        self.latest_right_header = None

        self.circles = []
        self.selected_circle_index = None
        self.drag_start = None
        self.drag_current = None
        self.dragging = False

        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, 'jsons'), exist_ok=True)

        self.create_subscription(Image, left_topic, self.image_callback_left, 10)
        self.create_subscription(Image, right_topic, self.image_callback_right, 10)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self.create_timer(1.0 / 30.0, self.render)

        self.get_logger().info(
            f'CircleAnnotation ready: image={left_topic}, save_dir={self.save_dir}'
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

    def image_callback_left(self, msg):
        try:
            image = self.image_msg_to_bgr(msg)
            if image is None or image.size == 0:
                self.get_logger().warn('Received empty left image')
                return
            self.latest_left_image = image.copy()
            self.latest_left_header = msg.header
        except Exception as exc:
            self.get_logger().error(f'left image callback failed: {exc}')

    def image_callback_right(self, msg):
        try:
            image = self.image_msg_to_bgr(msg)
            if image is None or image.size == 0:
                self.get_logger().warn('Received empty right image')
                return
            self.latest_right_image = image.copy()
            self.latest_right_header = msg.header
        except Exception as exc:
            self.get_logger().error(f'right image callback failed: {exc}')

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

            dx = self.drag_current[0] - self.drag_start[0]
            dy = self.drag_current[1] - self.drag_start[1]
            radius = int(round(np.hypot(dx, dy)))
            if radius < 5:
                self.selected_circle_index = self.find_circle_at(x, y)
                self.get_logger().info(
                    f'Selected circle index={self.selected_circle_index} at ({x}, {y})'
                )
            else:
                self.add_circle_from_drag()

    def find_circle_at(self, x, y):
        for idx, circle in enumerate(self.circles):
            cx, cy = circle['center']
            radius = circle['radius']
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2:
                return idx
        return None

    def prompt_for_value_for_last_circle(self):
        target_index = len(self.circles) - 1
        if target_index < 0 or target_index >= len(self.circles):
            return

        try:
            value_text = input(
                f'Enter numeric value for circle #{target_index + 1} (blank to skip): '
            ).strip()
            if value_text == '':
                self.circles[target_index]['value'] = None
                return
            value = float(value_text)
            self.circles[target_index]['value'] = value
            self.get_logger().info(
                f'Assigned value {value} to circle #{target_index + 1}'
            )
        except Exception as exc:
            self.get_logger().error(f'Failed to parse numeric value: {exc}')

    def assign_value_to_selected_circle(self):
        target_index = self.selected_circle_index
        if target_index is None and self.circles:
            target_index = len(self.circles) - 1

        if target_index is None or target_index < 0 or target_index >= len(self.circles):
            self.get_logger().warn('No circle selected for value input')
            return

        try:
            value_text = input(
                f'Enter numeric value for circle #{target_index + 1} (blank to skip): '
            ).strip()
            if value_text == '':
                self.circles[target_index]['value'] = None
                return
            value = float(value_text)
            self.circles[target_index]['value'] = value
            self.get_logger().info(
                f'Assigned value {value} to circle #{target_index + 1}'
            )
        except Exception as exc:
            self.get_logger().error(f'Failed to parse numeric value: {exc}')

    def add_circle_from_drag(self):
        if self.drag_start is None or self.drag_current is None:
            return

        dx = self.drag_current[0] - self.drag_start[0]
        dy = self.drag_current[1] - self.drag_start[1]
        radius = int(round(np.hypot(dx, dy)))
        if radius < 5:
            self.get_logger().warn('Circle is too small')
            return

        cx, cy = self.drag_start
        self.selected_circle_index = len(self.circles)
        self.circles.append({
            'center': (int(cx), int(cy)),
            'radius': int(radius),
            'value': None,
            'created_at': datetime.now().isoformat(timespec='seconds')
        })
        self.get_logger().info(
            f'Added circle #{len(self.circles)}: center={self.drag_start}, radius={radius}'
        )
        self.prompt_for_value_for_last_circle()

    def save_current_frame(self):
        if self.latest_left_image is None or self.latest_right_image is None:
            self.get_logger().warn('Need both left and right images to save')
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        left_path = os.path.join(self.save_dir, f'left_{timestamp}.png')
        right_path = os.path.join(self.save_dir, f'right_{timestamp}.png')
        circle_left_path = os.path.join(self.save_dir, f'circle_left_{timestamp}.png')
        info_path = os.path.join(self.save_dir, "jsons", f'circles_{timestamp}.json')

        cv2.imwrite(left_path, self.latest_left_image)
        cv2.imwrite(right_path, self.latest_right_image)

        annotated = self.latest_left_image.copy()
        for idx, circle in enumerate(self.circles, start=1):
            cx, cy = circle['center']
            radius = circle['radius']
            cv2.circle(annotated, (int(cx), int(cy)), int(radius), (0, 255, 255), 2)
            if circle.get('value') is not None:
                cv2.putText(
                    annotated,
                    f'{circle["value"]:.2f}'.rstrip('0').rstrip('.'),
                    (int(cx) - 20, int(cy) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        cv2.imwrite(circle_left_path, annotated)

        info = {
            'timestamp': timestamp,
            'left_width': int(self.latest_left_image.shape[1]),
            'left_height': int(self.latest_left_image.shape[0]),
            'right_width': int(self.latest_right_image.shape[1]),
            'right_height': int(self.latest_right_image.shape[0]),
            'circles': [
                {
                    'index': idx,
                    'center_x': int(circle['center'][0]),
                    'center_y': int(circle['center'][1]),
                    'radius': int(circle['radius']),
                    'value': circle.get('value'),
                    'created_at': circle['created_at'],
                }
                for idx, circle in enumerate(self.circles, start=1)
            ],
            'left_image': os.path.basename(left_path),
            'right_image': os.path.basename(right_path),
            'circle_left_image': os.path.basename(circle_left_path),
        }
        with open(info_path, 'w', encoding='utf-8') as fp:
            json.dump(info, fp, indent=2, ensure_ascii=False)

        self.get_logger().info(
            f'Saved {len(self.circles)} circles to {self.save_dir}'
        )

    def render(self):
        if self.latest_left_image is None:
            return

        display = self.latest_left_image.copy()
        for idx, circle in enumerate(self.circles, start=1):
            cx, cy = circle['center']
            radius = circle['radius']
            color = (0, 255, 255)
            if idx - 1 == self.selected_circle_index:
                color = (255, 255, 0)
            cv2.circle(display, (int(cx), int(cy)), int(radius), color, 2)
            if circle.get('value') is not None:
                cv2.putText(
                    display,
                    f'{circle["value"]:.2f}'.rstrip('0').rstrip('.'),
                    (int(cx) - 18, int(cy) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        if self.dragging and self.drag_start is not None and self.drag_current is not None:
            radius = int(round(np.hypot(
                self.drag_current[0] - self.drag_start[0],
                self.drag_current[1] - self.drag_start[1]
            )))
            cv2.circle(display, self.drag_start, radius, (0, 255, 0), 2)

        cv2.putText(
            display,
            'Drag to add circles. Enter=save. C=clear. Q=quit. V=assign value.',
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(self.window_name, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (13, 10):
            self.save_current_frame()
        elif key == ord('v') or key == ord('V'):
            self.assign_value_to_selected_circle()
        elif key == ord('c') or key == ord('C'):
            self.circles.clear()
            self.get_logger().info('Cleared all circles')
        elif key in (ord('q'), ord('Q'), 27):
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CircleAnnotation()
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
