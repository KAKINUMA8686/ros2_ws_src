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

# Locate s2m2 path robustly: prefer env var, installed package, or workspace repo
def find_s2m2_path():
    # 1) explicit override
    env = os.environ.get('S2M2_PATH')
    if env:
        env = os.path.abspath(env)
        if os.path.exists(env):
            if os.path.isdir(os.path.join(env, 'weights', 'pretrain_weights')):
                return env
            if os.path.basename(env) in ('pretrain_weights', 'weights'):
                return os.path.dirname(env)
            return env

    # 2) installed package (importable)
    try:
        import importlib.util
        spec = importlib.util.find_spec('s2m2')
        if spec and getattr(spec, 'submodule_search_locations', None):
            candidate = os.path.abspath(list(spec.submodule_search_locations)[0])
            for _ in range(8):
                if os.path.isdir(os.path.join(candidate, 'weights', 'pretrain_weights')):
                    return candidate
                parent = os.path.dirname(candidate)
                if parent == candidate:
                    break
                candidate = parent
    except Exception:
        pass

    # 3) search upward from this file for external/s2m2 (workspace layout)
    here = os.path.abspath(os.path.dirname(__file__))
    for _ in range(8):
        candidate = os.path.join(here, 'external', 's2m2')
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent

    return None


s2m2_path = find_s2m2_path()
if s2m2_path is None:
    # fallback to the original relative path for older workspace layouts
    s2m2_path = os.path.join(
        os.path.dirname(__file__),
        '../../..',
        'external',
        's2m2'
    )

# If the repo has a `src` dir (dev layout), add it to sys.path so local imports work.
if os.path.exists(os.path.join(s2m2_path, 'src')):
    sys.path.insert(0, os.path.join(s2m2_path, 'src'))

from s2m2.core.utils.model_utils import load_model, run_stereo_matching
from s2m2.core.utils.vis_utils import visualize_stereo_results_2d


class DisparityViewer(Node):

    def __init__(self):
        super().__init__('disparity_viewer')

        # Parameters
        self.declare_parameter('model_type', 'L')
        self.declare_parameter('num_refine', 3)
        self.declare_parameter('use_cuda', True)
        self.declare_parameter('debug_view', False)
        self.declare_parameter('debug_save_dir', '/tmp/disparity_viewer')

        model_type = self.get_parameter('model_type').value
        num_refine = self.get_parameter('num_refine').value
        use_cuda = self.get_parameter('use_cuda').value
        self.debug_view = self.get_parameter('debug_view').value
        self.debug_save_dir = self.get_parameter('debug_save_dir').value

        # Device
        self.device = torch.device(
            'cuda:0'
            if (use_cuda and torch.cuda.is_available())
            else 'cpu'
        )

        self.get_logger().info(f'Using device: {self.device}')

        self.bridge = CvBridge()

        # Topics
        self.declare_parameter('start_thinning_topic', '/start_thinning_d')
        self.declare_parameter('disparity_topic', '/disparity')
        # S2M2 の遮蔽マップ (0 = 遮蔽) と信頼度マップ (0〜1)。視差と同じ header で出す
        self.declare_parameter('occ_topic', '/disparity_occ')
        self.declare_parameter('conf_topic', '/disparity_conf')
        self.declare_parameter('left_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('right_topic', '/zed/zed_node/right/color/rect/image')

        start_thinning_topic = self.get_parameter('start_thinning_topic').value
        self.disparity_topic = self.get_parameter('disparity_topic').value
        occ_topic = self.get_parameter('occ_topic').value
        conf_topic = self.get_parameter('conf_topic').value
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
        self.logged_input_info = False

        # Publishers / Subscribers
        self.disparity_publisher = self.create_publisher(
            Image,
            self.disparity_topic,
            1
        )
        self.occ_publisher = self.create_publisher(Image, occ_topic, 1)
        self.conf_publisher = self.create_publisher(Image, conf_topic, 1)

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

        self.get_logger().info(
            'DisparityViewer initialized'
        )

    def image_msg_to_bgr(self, msg):
        image = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='passthrough'
        )

        encoding = msg.encoding.lower()

        if image is None:
            return None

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
            self.get_logger().warn(
                f'Unknown 4-channel encoding "{msg.encoding}", treating as BGRA'
            )
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        if image.shape[2] == 3:
            self.get_logger().warn(
                f'Unknown 3-channel encoding "{msg.encoding}", treating as BGR'
            )
            return image

        raise ValueError(
            f'Unsupported image shape/encoding: shape={image.shape}, encoding={msg.encoding}'
        )

    def synchronized_callback(self, left_msg, right_msg):

        try:
            # Debug
            # self.get_logger().info(
            #     f'Left encoding: {left_msg.encoding}'
            # )

            left_cv = self.image_msg_to_bgr(left_msg)
            right_cv = self.image_msg_to_bgr(right_msg)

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

            if not self.logged_input_info:
                # self.get_logger().info(
                #     f'Input encodings: left={left_msg.encoding}, right={right_msg.encoding}; '
                #     f'shapes: left={left_cv.shape}, right={right_cv.shape}; '
                #     f'ranges: left={int(left_cv.min())}-{int(left_cv.max())}, '
                #     f'right={int(right_cv.min())}-{int(right_cv.max())}'
                # )
                self.logged_input_info = True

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
                self.needs_processing = False

    def processing_loop(self):

        while rclpy.ok():

            try:

                with self.image_lock:

                    if (
                        self.left_image is None
                        or self.right_image is None
                    ):
                        time.sleep(0.001)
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

                # left_right_diff = cv2.absdiff(left, right)
                # self.get_logger().info(
                #     f'Input stats: left min/max/mean={int(left.min())}/{int(left.max())}/{left.mean():.1f}, '
                #     f'right min/max/mean={int(right.min())}/{int(right.max())}/{right.mean():.1f}, '
                #     f'left-right absdiff mean={left_right_diff.mean():.1f}'
                # )

                # Torch tensor
                left_torch = (
                    torch.from_numpy(left_rgb)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                ).to(self.device)

                right_torch = (
                    torch.from_numpy(right_rgb)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                ).to(self.device)

                # self.get_logger().info(
                #     'Running stereo matching...'
                # )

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
                # self.get_logger().info(
                #     f"pred_disp dtype: {pred_disp.dtype}"
                # )

                # self.get_logger().info(
                #     f"pred_disp shape: {pred_disp.shape}"
                # )

                # self.get_logger().info(
                #     f"type(pred_disp): {type(pred_disp)}"
                # )

                # numpy
                pred_disp_np = pred_disp.squeeze().cpu().numpy()
                pred_occ_np = pred_occ.squeeze().cpu().numpy()
                pred_conf_np = pred_conf.squeeze().cpu().numpy()

                # disp_finite = pred_disp_np[np.isfinite(pred_disp_np)]
                # conf_finite = pred_conf_np[np.isfinite(pred_conf_np)]
                # occ_finite = pred_occ_np[np.isfinite(pred_occ_np)]
                # if disp_finite.size > 0:
                #     conf_stats = 'nan/nan/nan'
                #     occ_stats = 'nan/nan/nan'
                #     if conf_finite.size > 0:
                #         conf_stats = (
                #             f'{conf_finite.min():.3f}/'
                #             f'{conf_finite.max():.3f}/'
                #             f'{conf_finite.mean():.3f}'
                #         )
                #     if occ_finite.size > 0:
                #         occ_stats = (
                #             f'{occ_finite.min():.3f}/'
                #             f'{occ_finite.max():.3f}/'
                #             f'{occ_finite.mean():.3f}'
                #         )
                #     self.get_logger().info(
                #         f'Raw output stats: '
                #         f'disp min/max/mean={disp_finite.min():.3f}/{disp_finite.max():.3f}/{disp_finite.mean():.3f}, '
                #         f'conf min/max/mean={conf_stats}, '
                #         f'occ min/max/mean={occ_stats}'
                #     )
                # else:
                #     self.get_logger().warn('Raw disparity has no finite values')

                # Publish occlusion / confidence first, so that env_points has them
                # when the disparity with the same header arrives
                try:
                    for publisher, data in (
                        (self.occ_publisher, pred_occ_np),
                        (self.conf_publisher, pred_conf_np),
                    ):
                        quality_msg = self.bridge.cv2_to_imgmsg(
                            data.astype(np.float32),
                            encoding='32FC1'
                        )
                        if header is not None:
                            quality_msg.header = header
                        publisher.publish(quality_msg)
                except Exception as publish_error:
                    self.get_logger().error(
                        f'Failed to publish occlusion/confidence: {publish_error}'
                    )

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

                # Visualization - ignore invalid/non-positive disparity when choosing display scale.
                disp_gray = np.nan_to_num(
                    pred_disp_np,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0
                ).astype(np.float32)
                valid_disp = disp_gray[np.isfinite(disp_gray) & (disp_gray > 0.0)]
                disp_min = float(np.min(disp_gray)) if disp_gray.size > 0 else 0.0
                disp_max = float(np.max(disp_gray)) if disp_gray.size > 0 else 0.0
                # self.get_logger().info(
                #     f'pred_disp range: {disp_min:.2f} to {disp_max:.2f} '
                #     f'valid_positive: {valid_disp.size}/{disp_gray.size} shape: {disp_gray.shape}'
                # )

                if valid_disp.size > 0:
                    lo = float(np.percentile(valid_disp, 2))
                    hi = float(np.percentile(valid_disp, 98))
                    if hi <= lo:
                        hi = float(valid_disp.max())
                        lo = float(valid_disp.min())

                    if hi > lo:
                        disp_u8 = np.clip(
                            (disp_gray - lo) * 255.0 / (hi - lo),
                            0,
                            255
                        ).astype(np.uint8)
                    else:
                        disp_u8 = np.zeros_like(disp_gray, dtype=np.uint8)
                        disp_u8[disp_gray > 0.0] = 128
                else:
                    disp_u8 = np.zeros_like(disp_gray, dtype=np.uint8)

                # self.get_logger().info(
                #     f'Display scale: disp_u8 min/max/mean='
                #     f'{int(disp_u8.min())}/{int(disp_u8.max())}/{disp_u8.mean():.1f}'
                # )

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

                # cv2.namedWindow('Disparity Map', cv2.WINDOW_NORMAL)
                # cv2.namedWindow('Disparity Overlay', cv2.WINDOW_NORMAL)
                # cv2.namedWindow('Stereo Pair', cv2.WINDOW_NORMAL)
                # cv2.namedWindow('Disparity Gray', cv2.WINDOW_NORMAL)
                # cv2.imshow('Disparity Map', disp_color)
                # if self.debug_view:
                #     cv2.imshow('Disparity Gray', disp_u8)
                #     cv2.imshow('Disparity Overlay', overlay)
                #     cv2.imshow('Stereo Pair', stereo_vis)


                # Save debug images for offline inspection
                # try:
                #     os.makedirs(self.debug_save_dir, exist_ok=True)
                #     timestamp = int(time.time() * 1000)
                #     for prefix in (str(timestamp), 'latest'):
                #         cv2.imwrite(os.path.join(self.debug_save_dir, f'{prefix}_left.png'), left)
                #         cv2.imwrite(os.path.join(self.debug_save_dir, f'{prefix}_right.png'), right)
                #         cv2.imwrite(os.path.join(self.debug_save_dir, f'{prefix}_stereo.png'), stereo_vis)
                #         cv2.imwrite(os.path.join(self.debug_save_dir, f'{prefix}_disp_u8.png'), disp_u8)
                #         cv2.imwrite(os.path.join(self.debug_save_dir, f'{prefix}_disp_color.png'), disp_color)
                #         cv2.imwrite(os.path.join(self.debug_save_dir, f'{prefix}_overlay.png'), overlay)
                #     np.save(os.path.join(self.debug_save_dir, 'latest_disp.npy'), pred_disp_np.astype(np.float32))
                #     np.save(os.path.join(self.debug_save_dir, 'latest_conf.npy'), pred_conf_np.astype(np.float32))
                #     np.save(os.path.join(self.debug_save_dir, 'latest_occ.npy'), pred_occ_np.astype(np.float32))
                #     self.get_logger().info(f'Debug images saved to {self.debug_save_dir}')
                # except Exception as save_error:
                #     self.get_logger().warn(f'Failed to save debug images: {save_error}')

                # key = cv2.waitKey(1)

                # if key == 27:
                #     rclpy.shutdown()
                #     break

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
