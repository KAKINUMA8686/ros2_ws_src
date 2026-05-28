#!/usr/bin/env python3

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class YOLODetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        
        # Parameters
        self.declare_parameter('conf_threshold', 0.5)
        self.declare_parameter('use_cuda', True)
        
        self.conf_threshold = self.get_parameter('conf_threshold').value
        use_cuda = self.get_parameter('use_cuda').value
        
        # Initialize device
        self.device = 'cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')
        
        # Ask user for model name
        print("\n" + "="*50)
        print("YOLOv8 Object Detector")
        print("="*50)
        user_input = input("Enter model name (e.g., best, yolov8n): ").strip()
        model_name = f'{user_input}.pt'
        print("="*50 + "\n")
        
        # Load YOLOv8 model (デフォルトモデル - COCO dataset)
        # りんご認識にはCOCOプレトレーンモデルで十分
        try:
            # Define weights directory path
            current_dir = Path(__file__).parent
            weights_dir = current_dir / 'weights'
            
            # Check if weights directory exists
            if not weights_dir.exists():
                self.get_logger().error(f'Weights directory not found: {weights_dir}')
                raise FileNotFoundError(f'Weights directory not found: {weights_dir}')
            
            # Build model file path
            model_path = weights_dir / model_name
            
            # Check if model file exists
            if not model_path.exists():
                self.get_logger().error(f'Model file not found: {model_path}')
                raise FileNotFoundError(f'Model file not found: {model_path}')
            
            # Load model from weights directory
            self.model = YOLO(str(model_path))
            self.model.to(self.device)
            self.get_logger().info(f'Loaded YOLOv8 model: {model_path}')
        except Exception as e:
            self.get_logger().error(f'Failed to load model: {str(e)}')
            raise
        
        # Initialize CV bridge
        self.bridge = CvBridge()
        
        # Create subscriber for left image from ZED camera
        self.image_sub = self.create_subscription(
            Image,
            '/zed/zed_node/left/color/rect/image',
            self.image_callback,
            10
        )
        
        self.get_logger().info('YOLODetector node initialized')
    
    def image_callback(self, msg):
        """Callback for image subscription"""
        try:
            # Convert ROS2 message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Run YOLO inference
            results = self.model(cv_image, conf=self.conf_threshold, verbose=False)
            
            # Draw bounding boxes on the image
            annotated_frame = results[0].plot()
            
            # Find apple detections if COCO model is used (apple class id: 47)
            # Display detection info
            if len(results[0].boxes) > 0:
                detected_classes = results[0].boxes.cls.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                
                # Get class names
                class_names = self.model.names
                
                for cls_id, conf in zip(detected_classes, confidences):
                    class_name = class_names[int(cls_id)]
                    if class_name == 'apple':
                        self.get_logger().info(f'Apple detected! Confidence: {conf:.2f}')
            
            # Display the result
            cv2.imshow('YOLO Detection', annotated_frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                rclpy.shutdown()
                
        except Exception as e:
            self.get_logger().error(f'Error processing image: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    
    try:
        detector = YOLODetector()
        rclpy.spin(detector)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
