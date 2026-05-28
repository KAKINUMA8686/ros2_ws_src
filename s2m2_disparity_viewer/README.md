# S2M2 Disparity Viewer

ROS2ノードを使用してZED左右カメラの画像をsubscribeし、S2M2モデルを使用してdisparity mapを計算し、OpenCVウィンドウで表示します。

## 要件

- ROS2 (Humble以上)
- PyTorch
- OpenCV
- s2m2パッケージ（外部フォルダに保存）
- cv_bridge

## インストール

1. パッケージをビルド：

```bash
cd ~/workspace/ros2_ws
colcon build --packages-select s2m2_disparity_viewer
```

2. セットアップスクリプトをソース：

```bash
source install/setup.bash
```

## 使用方法

### ノードの起動

```bash
ros2 run s2m2_disparity_viewer disparity_viewer
```

### パラメータ

- `model_type`: モデルサイズ (S, M, L, XL) - デフォルト: XL
- `num_refine`: 局所的な反復改善の回数 - デフォルト: 3
- `use_cuda`: CUDAの使用 - デフォルト: True

### パラメータを指定して起動

```bash
ros2 run s2m2_disparity_viewer disparity_viewer --ros-args -p model_type:=L -p use_cuda:=False
```

## 機能

- 左右の画像をROS2 topicからリアルタイムsubscribe
- S2M2ディープラーニングモデルを使用したステレオマッチング
- Disparity map（視差図）のリアルタイム計算
- OpenCVウィンドウでの可視化
  - Disparity map
  - Occlusion mask
  - Confidence map

## トピック

### 入力

- `/zed/zed_node/left/color/rect/image`: 左カメラ画像 (sensor_msgs/Image)
- `/zed/zed_node/right/color/rect/image`: 右カメラ画像 (sensor_msgs/Image)

## 終了

ウィンドウでESCキーを押すか、Ctrl+Cでノードを停止できます。

## トラブルシューティング

### CUDA メモリ不足エラー

より小さなモデルを使用：
```bash
ros2 run s2m2_disparity_viewer disparity_viewer --ros-args -p model_type:=S
```

### モデルウェイトが見つからない

s2m2の外部フォルダが正しく配置されていることを確認：
```bash
ls ~/workspace/ros2_ws/external/s2m2/weights/pretrain_weights/
```
