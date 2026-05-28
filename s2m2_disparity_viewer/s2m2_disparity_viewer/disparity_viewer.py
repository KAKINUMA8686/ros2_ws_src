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
from rclpy.executors import SingleThreadedExecutor

from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber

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
from s2m2.core.utils.vis_utils import visualize_stereo_results_2d


class DisparityViewer(Node):

    def __init__(self):
        super().__init__('disparity_viewer')

        # Parameters
        self.declare_parameter('model_type', 'S')
        self.declare_parameter('num_refine', 3)
        self.declare_parameter('use_cuda', True)

        model_type = self.get_parameter('model_type').value
        num_refine = self.get_parameter('num_refine').value
        use_cuda = self.get_parameter('use_cuda').value

        # Device
        self.device = torch.device(
            'cuda:0'
            if (use_cuda and torch.cuda.is_available())
            else 'cpu'
        )

        self.get_logger().info(f'Using device: {self.device}')

        # Load model
        weights_path = os.path.join(
            s2m2_path,
            'weights',
            'pretrain_weights'
        )

        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f'Weights not found: {weights_path}'
            )

        self.model = load_model(
            weights_path,
            model_type,
            True,
            num_refine,
            self.device
        )

        self.model.eval()

        self.get_logger().info(
            f'S2M2 model loaded: {model_type}'
        )

        self.bridge = CvBridge()

        # Topics
        self.declare_parameter('start_thinning_topic', '/start_thinning')
        self.declare_parameter('disparity_topic', '/disparity')
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('right_topic', '/zed/zed_node/right/color/rect/image')

        start_thinning_topic = self.get_parameter('start_thinning_topic').value
        self.disparity_topic = self.get_parameter('disparity_topic').value
        left_topic = self.get_parameter('left_topic').value
        right_topic = self.get_parameter('right_topic').value

        # State
        self.left_image = None
        self.right_image = None
        self.latest_header = None
        self.pending_inference = False
        self.image_lock = threading.Lock()
        self.processing = False
        self.needs_processing = False

        # Publishers / Subscribers
        self.disparity_publisher = self.create_publisher(
            Image,
            self.disparity_topic,
            1
        )

        self.start_thinning_subscriber = self.create_subscription(
            Bool,
            start_thinning_topic,
            self.start_thinning_callback,
            10
        )

        left_sub = Subscriber(
            self,
            Image,
            left_topic
        )

        right_sub = Subscriber(
            self,
            Image,
            right_topic
        )

        # Synchronizer
        self.sync = ApproximateTimeSynchronizer(
            [left_sub, right_sub],
            queue_size=5,
            slop=0.02
        )

        self.sync.registerCallback(
            self.synchronized_callback
        )

        # Processing thread
        self.processing_thread = threading.Thread(
            target=self.processing_loop,
            daemon=True
        )

        self.processing_thread.start()

        self.get_logger().info(
            'DisparityViewer initialized'
        )

    def synchronized_callback(self, left_msg, right_msg):

        try:
            # Debug
            # self.get_logger().info(
            #     f'Left encoding: {left_msg.encoding}'
            # )

            # IMPORTANT:
            # use passthrough for ZED bgra8
            left_cv = self.bridge.imgmsg_to_cv2(
                left_msg,
                desired_encoding='passthrough'
            )

            right_cv = self.bridge.imgmsg_to_cv2(
                right_msg,
                desired_encoding='passthrough'
            )

            # self.get_logger().info(
            #     f"type(left_cv) = {type(left_cv)}"
            # )

            # self.get_logger().info(
            #     f"type(right_cv) = {type(right_cv)}"
            # )

            # Empty check
            if left_cv is None or right_cv is None:
                self.get_logger().warn(
                    'Received None image'
                )
                return

            if left_cv.size == 0 or right_cv.size == 0:
                self.get_logger().warn(
                    'Received empty image'
                )
                return

            # BGRA -> BGR
            if len(left_cv.shape) == 3:

                if left_cv.shape[2] == 4:
                    left_cv = cv2.cvtColor(
                        left_cv,
                        cv2.COLOR_BGRA2BGR
                    )

                if right_cv.shape[2] == 4:
                    right_cv = cv2.cvtColor(
                        right_cv,
                        cv2.COLOR_BGRA2BGR
                    )

            with self.image_lock:

                # only keep latest frame
                self.left_image = left_cv.copy()
                self.right_image = right_cv.copy()
                self.latest_header = left_msg.header

                if self.pending_inference:
                    self.needs_processing = True
                    self.pending_inference = False

        except Exception as e:

            self.get_logger().error(
                f'Callback error: {e}'
            )

    def start_thinning_callback(self, msg):
        if msg.data:
            self.get_logger().info('start_thinning flag received: trigger one inference')
            with self.image_lock:
                self.pending_inference = True
                if self.left_image is not None and self.right_image is not None:
                    self.needs_processing = True
                    self.pending_inference = False
        else:
            self.get_logger().info('start_thinning flag received: cancel pending inference')
            with self.image_lock:
                self.pending_inference = False

    def processing_loop(self):

        while rclpy.ok():

            try:

                with self.image_lock:

                    if (
                        self.left_image is None
                        or self.right_image is None
                    ):
                        time.sleep(0.01)
                        continue

                    if self.processing or not self.needs_processing:
                        time.sleep(0.01)
                        continue

                    self.processing = True
                    self.needs_processing = False

                    left = self.left_image.copy()
                    right = self.right_image.copy()
                    header = self.latest_header

                # BGR -> RGB
                left_rgb = cv2.cvtColor(
                    left,
                    cv2.COLOR_BGR2RGB
                )

                right_rgb = cv2.cvtColor(
                    right,
                    cv2.COLOR_BGR2RGB
                )

                # Torch tensor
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

                self.get_logger().info(
                    'Running stereo matching...'
                )

                # Inference
                with torch.no_grad():

                    pred_disp, pred_occ, pred_conf, _, _ = (
                        run_stereo_matching(
                            self.model,
                            left_torch,
                            right_torch,
                            self.device
                        )
                    )
                self.get_logger().info(
                    f"pred_disp dtype: {pred_disp.dtype}"
                )

                self.get_logger().info(
                    f"pred_disp shape: {pred_disp.shape}"
                )

                self.get_logger().info(
                    f"type(pred_disp): {type(pred_disp)}"
                )

                # numpy
                pred_disp_np = pred_disp.squeeze().cpu().numpy()
                pred_occ_np = pred_occ.squeeze().cpu().numpy()
                pred_conf_np = pred_conf.squeeze().cpu().numpy()

                # Publish disparity image
                try:
                    disparity_msg = self.bridge.cv2_to_imgmsg(
                        pred_disp_np.astype(np.float32),
                        encoding='32FC1'
                    )
                    if header is not None:
                        disparity_msg.header = header
                    self.disparity_publisher.publish(disparity_msg)
                except Exception as publish_error:
                    self.get_logger().error(
                        f'Failed to publish disparity image: {publish_error}'
                    )

                # Visualization - build a reliable color disparity map from raw disparity values
                disp_gray = np.nan_to_num(pred_disp_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                disp_min = float(np.min(disp_gray)) if disp_gray.size > 0 else 0.0
                disp_max = float(np.max(disp_gray)) if disp_gray.size > 0 else 0.0
                disp_range = disp_max - disp_min
                self.get_logger().info(f'pred_disp range: {disp_min:.2f} to {disp_max:.2f} shape: {disp_gray.shape}')

                if disp_gray.size == 0:
                    disp_u8 = np.zeros_like(disp_gray, dtype=np.uint8)
                elif disp_range > 1e-3:
                    disp_u8 = cv2.normalize(
                        disp_gray,
                        None,
                        alpha=0,
                        beta=255,
                        norm_type=cv2.NORM_MINMAX,
                        dtype=cv2.CV_8U
                    )
                else:
                    if disp_max > 0.0:
                        disp_u8 = np.full_like(disp_gray, 128, dtype=np.uint8)
                    else:
                        disp_u8 = np.zeros_like(disp_gray, dtype=np.uint8)

                if disp_u8.max() == 0 and disp_max > 0.0:
                    # fallback to a simple scale when normalization failed due to tiny range
                    disp_u8 = np.clip((disp_gray / max(disp_max, 1e-3)) * 255.0, 0, 255).astype(np.uint8)

                disp_u8 = cv2.equalizeHist(disp_u8)
                disp_color = cv2.applyColorMap(disp_u8, cv2.COLORMAP_JET)

                # Also overlay the disparity color map on the left image for easier visual evaluation
                overlay = left.copy()
                if disp_u8.max() > 0:
                    disp_mask = disp_u8 > 0
                    weighted = cv2.addWeighted(left, 0.6, disp_color, 0.4, 0)
                    overlay[disp_mask] = weighted[disp_mask]

                left_bgr = left
                right_bgr = right
                stereo_vis = np.hstack((left_bgr, right_bgr)) if left_bgr.size and right_bgr.size else left_bgr

                # self.get_logger().info(f'left min={int(left.min())} max={int(left.max())} right min={int(right.min())} max={int(right.max())} disp_u8 max={int(disp_u8.max())}')

                cv2.namedWindow('Disparity Map', cv2.WINDOW_NORMAL)
                # cv2.namedWindow('Disparity Overlay', cv2.WINDOW_NORMAL)
                # cv2.namedWindow('Stereo Pair', cv2.WINDOW_NORMAL)
                # cv2.namedWindow('Disparity Gray', cv2.WINDOW_NORMAL)
                cv2.imshow('Disparity Map', disp_color)
                # cv2.imshow('Disparity Gray', disp_u8)
                # cv2.imshow('Disparity Overlay', overlay)
                # cv2.imshow('Stereo Pair', stereo_vis)


                # Save debug images for offline inspection
                # try:
                #     save_dir = '/tmp/disparity_viewer'
                #     os.makedirs(save_dir, exist_ok=True)
                #     timestamp = int(time.time() * 1000)
                #     cv2.imwrite(os.path.join(save_dir, f'{timestamp}_left.png'), left)
                #     cv2.imwrite(os.path.join(save_dir, f'{timestamp}_right.png'), right)
                #     cv2.imwrite(os.path.join(save_dir, f'{timestamp}_disp_u8.png'), disp_u8)
                #     cv2.imwrite(os.path.join(save_dir, f'{timestamp}_disp_color.png'), disp_color)
                #     cv2.imwrite(os.path.join(save_dir, f'{timestamp}_overlay.png'), overlay)
                #     self.get_logger().info(f'Debug images saved to {save_dir}')
                # except Exception as save_error:
                #     self.get_logger().warn(f'Failed to save debug images: {save_error}')

                key = cv2.waitKey(1)

                if key == 27:
                    rclpy.shutdown()
                    break

            except Exception as e:

                self.get_logger().error(
                    f'Processing error: {e}'
                )

            finally:

                with self.image_lock:
                    self.processing = False

            time.sleep(0.01)


def main(args=None):

    rclpy.init(args=args)

    viewer = None

    try:

        viewer = DisparityViewer()

        executor = SingleThreadedExecutor()

        executor.add_node(viewer)

        while rclpy.ok():

            executor.spin_once(
                timeout_sec=0.01
            )

            time.sleep(0.001)

    except KeyboardInterrupt:
        pass

    finally:

        cv2.destroyAllWindows()

        if viewer is not None:
            viewer.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':
    main()