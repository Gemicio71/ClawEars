#!/usr/bin/env python3
"""
VAD 语音触发监听程序
======================
持续监听麦克风，检测到人说话就录音，停嘴后保存为 WAV 文件。

依赖: sounddevice, webrtcvad
用法:  python vad_listener.py [--threshold 0-3] [--silence-frames N] [--speech-frames N] [--device ID] [--list-devices]
"""

import argparse
import os
import signal
import sys
import time
import wave
from datetime import datetime

# --- 解决 libportaudio 查找问题 ---
# sounddevice 依赖 portaudio 系统库。若系统级 libportaudio2 未安装，
# 就从 ~/.local/lib 寻找并预加载，同时 monkey-patch find_library 让 cffi 能找到。
import ctypes.util as _ctu
_LIBPA_PATH = os.path.expanduser("~/.local/lib/libportaudio.so.2")
if os.path.isfile(_LIBPA_PATH):
    import ctypes
    _old_find = _ctu.find_library
    def _patched_find(name):
        if name == "portaudio":
            return _LIBPA_PATH
        return _old_find(name)
    _ctu.find_library = _patched_find
    try:
        ctypes.CDLL(_LIBPA_PATH, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

import sounddevice as sd
import webrtcvad

# --- 常量 ---
SAMPLE_RATE = 16000       # 采样率 16kHz
FRAME_DURATION_MS = 30    # VAD 帧时长 30ms
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # 480 样本/帧
CHANNELS = 1              # 单声道
DTYPE = "int16"            # 16 位 PCM
CAPTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")


# --- 工具函数 ---

def list_devices():
    """打印所有可用音频设备并退出"""
    print("=" * 60)
    print("可用音频输入设备：")
    print("=" * 60)
    devices = sd.query_devices()
    print(sd.query_devices())
    print("=" * 60)
    input_devices = [
        (i, d) for i, d in enumerate(devices) if d["max_input_channels"] > 0
    ]
    if input_devices:
        print("\n推荐输入设备：")
        for idx, dev in input_devices:
            print(f"  {idx}: {dev['name']} (输入通道: {dev['max_input_channels']})")
    sys.exit(0)


def get_timestamp():
    """返回当前时间戳字符串，用于文件名"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_wav(pcm_data: bytes, filepath: str):
    """
    将 PCM int16 bytes 写入 WAV 文件
    """
    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 → 2 字节
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_data)
    return os.path.getsize(filepath)


def pcm_to_int16(pcm_bytes: bytes) -> list:
    """将 PCM bytes 转为 int16 列表，供 webrtcvad 使用（wehrtcvad 接收 bytes 即可，不需要转换）"""
    return pcm_bytes


# --- VAD 监听器 ---

class VadListener:
    """
    VAD 语音触发监听器
    
    工作流：
      1. 持续采集音频流，逐帧做 VAD
      2. 连续语音 ≥ speech_frames 帧 → 开始缓存
      3. 连续静默 ≥ silence_frames 帧 → 停止缓存并保存
      4. 缓存时长不足 0.5s → 丢弃
      5. 录音结束后 cooldown 1 秒再继续
    """

    def __init__(
        self,
        vad_mode: int = 1,
        silence_frames: int = 50,
        speech_frames: int = 3,
        device: int | None = None,
    ):
        self.vad = webrtcvad.Vad(vad_mode)
        self.silence_frames = silence_frames
        self.speech_frames = speech_frames
        self.device = device

        # 确保 captures 目录存在
        os.makedirs(CAPTURES_DIR, exist_ok=True)

        # 运行状态
        self.running = False
        self._cooldown_until = 0.0  # 时间戳，cooldown 期间不触发

    def _is_in_cooldown(self) -> bool:
        """检查是否在录音结束后的 cooldown 期内"""
        return time.monotonic() < self._cooldown_until

    def _reset_cooldown(self, cooldown_seconds: float = 1.0):
        """设置 cooldown"""
        self._cooldown_until = time.monotonic() + cooldown_seconds

    def process_stream(self):
        """
        主循环：阻塞式读取音频流，逐帧 VAD 检测
        """
        self.running = True

        # 流状态
        buffer = b""             # 当前录音缓存的 PCM 数据
        recording = False        # 是否正在录音
        speech_count = 0         # 连续语音帧计数
        silence_count = 0        # 连续静默帧计数
        recording_start_time = 0.0
        recording_start_str = ""

        print("[VAD] 监听中... (Ctrl+C 退出)")

        def audio_callback(indata, frames, callback_time, status):
            """sounddevice 回调函数，每帧调用一次"""
            # 这个函数是非阻塞回调，但我们不在这里做 VAD 逻辑
            # 因为 webtrcvad 需要 16-bit PCM，sounddevice 默认 float64
            # 我们使用 InputStream 时指定 dtype='int16'
            pass

        # 使用 InputStream 阻塞模式逐块读取
        # 每次读取一个 VAD 帧才能实时处理
        # 注意：chunksize=FRAME_SIZE 且 blocking 模式下用 read()
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype=DTYPE,
                device=self.device,
                blocksize=FRAME_SIZE,
            ) as stream:
                while self.running:
                    # 阻塞读取一帧（30ms）
                    frame, overflowed = stream.read(FRAME_SIZE)

                    # 转成 bytes（int16 array → raw bytes）
                    frame_bytes = frame.tobytes()

                    # 检查 cooldown
                    if self._is_in_cooldown():
                        # cooldown 期间持续读取但不处理 VAD
                        # 避免阻塞式读取停顿影响后续
                        if recording:
                            # 如果 cooldown 开始时还在录音，结束它
                            recording = False
                            buffer = b""
                            speech_count = 0
                            silence_count = 0
                        continue

                    # --- VAD 检测 ---
                    is_speech = self.vad.is_speech(frame_bytes, SAMPLE_RATE)

                    if is_speech:
                        silence_count = 0
                        speech_count += 1
                    else:
                        speech_count = 0
                        silence_count += 1

                    # --- 状态机 ---
                    if not recording and speech_count >= self.speech_frames:
                        # 开始录音
                        recording = True
                        recording_start_time = time.time()
                        recording_start_str = get_timestamp()
                        buffer = frame_bytes  # 包含当前帧
                        silence_count = 0
                        print(f"[VAD] 开始录音")

                    elif recording and silence_count >= self.silence_frames:
                        # 停止录音
                        duration = time.time() - recording_start_time
                        self._finish_recording(buffer, duration, recording_start_str)
                        recording = False
                        buffer = b""
                        speech_count = 0
                        silence_count = 0
                        self._reset_cooldown()

                    elif recording:
                        # 录音中，持续缓存
                        buffer += frame_bytes

                    # 非录音状态且无活动，只是静默等待——不需要任何操作

        except KeyboardInterrupt:
            pass
        except Exception as e:
            print(f"[VAD] 错误: {e}", file=sys.stderr)
            raise
        finally:
            # 如果退出时还在录音，保存并退出
            if recording and len(buffer) > 0:
                duration = time.time() - recording_start_time
                self._finish_recording(buffer, duration, recording_start_str)

    def _finish_recording(self, pcm_data: bytes, duration: float, timestamp_str: str):
        """
        处理录音结束：检查时长，决定保存或丢弃
        """
        # 检查时长是否 < 0.5 秒
        if duration < 0.5 or len(pcm_data) < SAMPLE_RATE:  # SAMPLE_RATE samples ≈ 1 秒
            # 保守一点，少于 0.5 秒直接丢弃
            actual_duration = len(pcm_data) / SAMPLE_RATE / 2  # int16 字节数 / 2 = 样本数
            if duration < 0.5:
                print(f"[VAD] 丢弃 ({duration:.1f}s)")
            else:
                print(f"[VAD] 丢弃 ({actual_duration:.1f}s)")
            return

        # 保存 WAV
        filename = f"{timestamp_str}.wav"
        filepath = os.path.join(CAPTURES_DIR, filename)
        file_size = save_wav(pcm_data, filepath)
        actual_duration = len(pcm_data) / 2 / SAMPLE_RATE  # bytes → samples → seconds
        print(f"[VAD] 录音结束 ({actual_duration:.1f}s) → {filename} ({file_size/1024:.1f}KB)")

    def stop(self):
        """停止监听"""
        self.running = False


def main():
    parser = argparse.ArgumentParser(
        description="VAD 语音触发监听程序 — 检测人说话就录音，停嘴后保存 WAV"
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=1,
        choices=[0, 1, 2, 3],
        help="VAD 模式，0-3，0 最宽松，3 最严格（默认 1）",
    )
    parser.add_argument(
        "--silence-frames",
        type=int,
        default=50,
        help="判定静默的连续无语音帧数（默认 50，约 1.5 秒）",
    )
    parser.add_argument(
        "--speech-frames",
        type=int,
        default=3,
        help="判定说话的连续语音帧数（默认 3，约 90ms）",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="音频输入设备 ID（默认自动选择）",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出可用音频设备并退出",
    )

    args = parser.parse_args()

    # 设备列表模式
    if args.list_devices:
        list_devices()

    # 创建监听器
    listener = VadListener(
        vad_mode=args.threshold,
        silence_frames=args.silence_frames,
        speech_frames=args.speech_frames,
        device=args.device,
    )

    # 注册 SIGINT 优雅退出
    def signal_handler(sig, frame):
        print("\n[VAD] 正在退出...")
        listener.stop()

    signal.signal(signal.SIGINT, signal_handler)

    # 启动主循环
    try:
        listener.process_stream()
    except KeyboardInterrupt:
        # 可能 signal handler 没有捕获到，再加一层保护
        listener.stop()
    finally:
        print("[VAD] 已退出")


if __name__ == "__main__":
    main()
