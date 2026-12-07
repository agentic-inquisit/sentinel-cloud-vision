from sentinel.v1 import inference_pb2 as _inference_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Frame(_message.Message):
    __slots__ = ("stream_id", "seq", "capture_ts_us", "jpeg", "width", "height")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    CAPTURE_TS_US_FIELD_NUMBER: _ClassVar[int]
    JPEG_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    seq: int
    capture_ts_us: int
    jpeg: bytes
    width: int
    height: int
    def __init__(self, stream_id: _Optional[str] = ..., seq: _Optional[int] = ..., capture_ts_us: _Optional[int] = ..., jpeg: _Optional[bytes] = ..., width: _Optional[int] = ..., height: _Optional[int] = ...) -> None: ...

class Detection(_message.Message):
    __slots__ = ("stream_id", "seq", "capture_ts_us", "objects", "served_by", "frames_dropped", "latency_ms")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    CAPTURE_TS_US_FIELD_NUMBER: _ClassVar[int]
    OBJECTS_FIELD_NUMBER: _ClassVar[int]
    SERVED_BY_FIELD_NUMBER: _ClassVar[int]
    FRAMES_DROPPED_FIELD_NUMBER: _ClassVar[int]
    LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    seq: int
    capture_ts_us: int
    objects: _containers.RepeatedCompositeFieldContainer[_inference_pb2.DetectedObject]
    served_by: _inference_pb2.ServedBy
    frames_dropped: int
    latency_ms: float
    def __init__(self, stream_id: _Optional[str] = ..., seq: _Optional[int] = ..., capture_ts_us: _Optional[int] = ..., objects: _Optional[_Iterable[_Union[_inference_pb2.DetectedObject, _Mapping]]] = ..., served_by: _Optional[_Union[_inference_pb2.ServedBy, _Mapping]] = ..., frames_dropped: _Optional[int] = ..., latency_ms: _Optional[float] = ...) -> None: ...

class Image(_message.Message):
    __slots__ = ("jpeg",)
    JPEG_FIELD_NUMBER: _ClassVar[int]
    jpeg: bytes
    def __init__(self, jpeg: _Optional[bytes] = ...) -> None: ...

class DetectionResult(_message.Message):
    __slots__ = ("objects", "served_by", "latency_ms")
    OBJECTS_FIELD_NUMBER: _ClassVar[int]
    SERVED_BY_FIELD_NUMBER: _ClassVar[int]
    LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    objects: _containers.RepeatedCompositeFieldContainer[_inference_pb2.DetectedObject]
    served_by: _inference_pb2.ServedBy
    latency_ms: float
    def __init__(self, objects: _Optional[_Iterable[_Union[_inference_pb2.DetectedObject, _Mapping]]] = ..., served_by: _Optional[_Union[_inference_pb2.ServedBy, _Mapping]] = ..., latency_ms: _Optional[float] = ...) -> None: ...
