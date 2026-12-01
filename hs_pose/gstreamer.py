import threading

from hs_pose.gstreamer_runtime import configure_frozen_gstreamer

configure_frozen_gstreamer()

import gi
import numpy as np

from hs_pose.constants import APPSINK_MAX_BUFFERS, FRAME_WAIT_TIMEOUT_MS, STREAM_CONNECT_TIMEOUT_MS


gi.require_version("Gst", "1.0")
from gi.repository import Gst


_GST_INIT_LOCK = threading.Lock()
_GST_INITIALIZED = False

DECODER_PRIORITY = ("nvh264dec", "d3d11h264dec", "avdec_h264")
DECODER_STAGES = {
    "nvh264dec": "nvh264dec max-display-delay=0 num-output-surfaces=1",
    "d3d11h264dec": "d3d11h264dec",
    "avdec_h264": "avdec_h264 max-threads=1",
}
TRANSPORT_PROTOCOLS = {"udp": "udp", "tcp": "tcp"}


def ensure_gst_initialized() -> None:
    global _GST_INITIALIZED
    with _GST_INIT_LOCK:
        if _GST_INITIALIZED:
            return
        Gst.init([])
        _GST_INITIALIZED = True


def build_pipeline_string(rtsp_url: str, transport: str, decoder: str) -> str:
    if transport not in TRANSPORT_PROTOCOLS:
        raise ValueError(f"Unsupported transport: {transport}")
    if decoder not in DECODER_STAGES:
        raise ValueError(f"Unsupported decoder: {decoder}")

    decoder_stage = DECODER_STAGES[decoder]
    common_tail = (
        "rtph264depay request-keyframe=true wait-for-keyframe=false ! "
        "h264parse ! "
        f"{decoder_stage} ! "
        "videoconvert ! "
        "video/x-raw,format=BGR ! "
        f"appsink name=appsink emit-signals=false max-buffers={APPSINK_MAX_BUFFERS} "
        "leaky-type=downstream sync=false qos=false processing-deadline=0 "
        "enable-last-sample=false wait-on-eos=false"
    )

    if transport == "udp":
        return (
            f'rtspsrc location="{rtsp_url}" protocols=udp latency=0 buffer-mode=none '
            "drop-on-latency=true do-retransmission=false udp-buffer-size=262144 "
            "timeout=2000000 tcp-timeout=2000000 ! "
            + common_tail
        )

    return (
        f'rtspsrc location="{rtsp_url}" protocols=tcp latency=0 buffer-mode=none '
        "drop-on-latency=true tcp-timestamp=true timeout=2000000 tcp-timeout=2000000 ! "
        + common_tail
    )


class GstRtspCapture:
    def __init__(
        self, rtsp_url: str, preferred_transport: str = "tcp",
        preferred_decoder: str | None = None,
    ) -> None:
        self.rtsp_url = rtsp_url
        self.preferred_transport = preferred_transport.lower()
        self.preferred_decoder = preferred_decoder
        self.pipeline = None
        self.appsink = None
        self.bus = None
        self.active_transport = None
        self.active_decoder = None
        self._prefetched_frame = None
        self.last_pts_ns = None
        self.last_pipeline_lag_ms = None
        self.source_width = 0
        self.source_height = 0
        self.nominal_fps = 0.0

    def start(self) -> None:
        ensure_gst_initialized()
        decoder = self._select_decoder()
        no_frame_seen = False

        for transport in self._transport_attempt_order():
            self.stop()
            self._start_pipeline(transport, decoder)
            frame = self.read_latest(timeout_ms=STREAM_CONNECT_TIMEOUT_MS)
            if frame is not None:
                self._prefetched_frame = frame
                self.active_transport = transport.upper()
                self.active_decoder = decoder
                return

            error_message = self._poll_bus_error()
            self.stop()

            if error_message is None:
                no_frame_seen = True

        if no_frame_seen:
            raise RuntimeError("Connected but no video frames were received.")
        raise RuntimeError("Unable to open RTSP stream.")

    def _transport_attempt_order(self):
        if self.preferred_transport == "udp":
            return ("udp", "tcp")
        if self.preferred_transport == "auto":
            return ("tcp", "udp")
        return ("tcp", "udp")

    def read_latest(self, timeout_ms: int = FRAME_WAIT_TIMEOUT_MS):
        if self._prefetched_frame is not None:
            frame = self._prefetched_frame
            self._prefetched_frame = None
            return frame

        if self.appsink is None:
            return None

        timeout_ns = int(timeout_ms * 1_000_000)
        sample = self.appsink.emit("try-pull-sample", timeout_ns)
        if sample is None:
            return None

        try:
            return self._sample_to_bgr_frame(sample)
        finally:
            sample = None

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
        self.pipeline = None
        self.appsink = None
        self.bus = None
        self.active_transport = None
        self.active_decoder = None
        self._prefetched_frame = None
        self.last_pts_ns = None
        self.last_pipeline_lag_ms = None

    def poll_runtime_error(self):
        error_message = self._poll_bus_error()
        if error_message is None:
            return None
        return f"Stream error: {error_message}"

    def _select_decoder(self) -> str:
        ensure_gst_initialized()
        if self.preferred_decoder is not None:
            if Gst.ElementFactory.find(self.preferred_decoder):
                return self.preferred_decoder
            raise RuntimeError(f"GStreamer decoder is unavailable: {self.preferred_decoder}")
        for decoder in DECODER_PRIORITY:
            if Gst.ElementFactory.find(decoder):
                return decoder
        raise RuntimeError(
            "No supported H.264 decoder was found in the local GStreamer install."
        )

    def _start_pipeline(self, transport: str, decoder: str) -> None:
        pipeline_description = build_pipeline_string(self.rtsp_url, transport, decoder)
        pipeline = Gst.parse_launch(pipeline_description)
        appsink = pipeline.get_by_name("appsink")
        if appsink is None:
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("Unable to open RTSP stream.")

        self.pipeline = pipeline
        self.appsink = appsink
        self.bus = pipeline.get_bus()

        state_change = pipeline.set_state(Gst.State.PLAYING)
        if state_change == Gst.StateChangeReturn.FAILURE:
            self.stop()
            raise RuntimeError("Unable to open RTSP stream.")

    def _poll_bus_error(self):
        if self.bus is None:
            return None

        while True:
            message = self.bus.timed_pop_filtered(
                0, Gst.MessageType.ERROR | Gst.MessageType.EOS
            )
            if message is None:
                return None

            if message.type == Gst.MessageType.ERROR:
                err, _debug = message.parse_error()
                return err.message
            if message.type == Gst.MessageType.EOS:
                return "EOS"

    def _sample_to_bgr_frame(self, sample):
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        width = structure.get_value("width")
        height = structure.get_value("height")
        self.source_width = width
        self.source_height = height
        has_fps, numerator, denominator = structure.get_fraction("framerate")
        if has_fps and denominator:
            self.nominal_fps = numerator / denominator

        buffer = sample.get_buffer()
        if buffer.pts != Gst.CLOCK_TIME_NONE:
            self.last_pts_ns = int(buffer.pts)
            clock = self.pipeline.get_clock() if self.pipeline is not None else None
            if clock is not None:
                running_ns = clock.get_time() - self.pipeline.get_base_time()
                self.last_pipeline_lag_ms = max(0.0, (running_ns - buffer.pts) / 1_000_000)
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return None

        try:
            frame = np.frombuffer(map_info.data, dtype=np.uint8)
            frame = frame.reshape((height, width, 3)).copy()
        finally:
            buffer.unmap(map_info)

        return frame


class GstPreviewCapture:
    """OpenCV-like adapter for a leaky, hardware-decoded RTSP preview."""

    def __init__(self, rtsp_url: str) -> None:
        ensure_gst_initialized()
        errors = []
        self.capture = None
        available_decoders = 0
        for decoder in DECODER_PRIORITY:
            if not Gst.ElementFactory.find(decoder):
                continue
            available_decoders += 1
            candidate = GstRtspCapture(rtsp_url, preferred_decoder=decoder)
            try:
                candidate.start()
            except Exception as exc:
                candidate.stop()
                errors.append(f"{decoder}: {exc}")
                continue
            self.capture = candidate
            break
        if self.capture is None:
            if not available_decoders:
                raise ImportError("No supported GStreamer H.264 decoder is installed.")
            raise RuntimeError("GStreamer preview could not start: " + "; ".join(errors))

    @property
    def active_decoder(self) -> str:
        return self.capture.active_decoder

    @property
    def pipeline_lag_ms(self) -> float | None:
        return self.capture.last_pipeline_lag_ms

    def isOpened(self) -> bool:
        return self.capture.pipeline is not None

    def read(self):
        frame = self.capture.read_latest(timeout_ms=1000)
        if frame is None:
            error = self.capture.poll_runtime_error()
            if error is not None:
                raise RuntimeError(error)
        return frame is not None, frame

    def get(self, property_id: int) -> float:
        import cv2

        if property_id == cv2.CAP_PROP_FPS:
            return self.capture.nominal_fps
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return self.capture.source_width
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.capture.source_height
        if property_id == cv2.CAP_PROP_PTS and self.capture.last_pts_ns is not None:
            return self.capture.last_pts_ns / 1_000_000_000 * self.capture.nominal_fps
        return 0.0

    def release(self) -> None:
        self.capture.stop()
