from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Channel(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CHANNEL_ROLL: _ClassVar[Channel]
    CHANNEL_PITCH: _ClassVar[Channel]
    CHANNEL_ROLL_RATE: _ClassVar[Channel]
    CHANNEL_PITCH_RATE: _ClassVar[Channel]
    CHANNEL_YAW_RATE: _ClassVar[Channel]
    CHANNEL_VX: _ClassVar[Channel]
    CHANNEL_VY: _ClassVar[Channel]
    CHANNEL_VZ: _ClassVar[Channel]
    CHANNEL_BATT_V: _ClassVar[Channel]
    CHANNEL_BATT_A: _ClassVar[Channel]
    CHANNEL_VIB_X: _ClassVar[Channel]
    CHANNEL_VIB_Y: _ClassVar[Channel]
    CHANNEL_VIB_Z: _ClassVar[Channel]
    CHANNEL_MOTOR_MEAN: _ClassVar[Channel]
    CHANNEL_MOTOR_SPREAD: _ClassVar[Channel]
CHANNEL_ROLL: Channel
CHANNEL_PITCH: Channel
CHANNEL_ROLL_RATE: Channel
CHANNEL_PITCH_RATE: Channel
CHANNEL_YAW_RATE: Channel
CHANNEL_VX: Channel
CHANNEL_VY: Channel
CHANNEL_VZ: Channel
CHANNEL_BATT_V: Channel
CHANNEL_BATT_A: Channel
CHANNEL_VIB_X: Channel
CHANNEL_VIB_Y: Channel
CHANNEL_VIB_Z: Channel
CHANNEL_MOTOR_MEAN: Channel
CHANNEL_MOTOR_SPREAD: Channel

class Window(_message.Message):
    __slots__ = ("seq", "t_start", "t_end", "rows", "cols", "values")
    SEQ_FIELD_NUMBER: _ClassVar[int]
    T_START_FIELD_NUMBER: _ClassVar[int]
    T_END_FIELD_NUMBER: _ClassVar[int]
    ROWS_FIELD_NUMBER: _ClassVar[int]
    COLS_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    seq: int
    t_start: float
    t_end: float
    rows: int
    cols: int
    values: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, seq: _Optional[int] = ..., t_start: _Optional[float] = ..., t_end: _Optional[float] = ..., rows: _Optional[int] = ..., cols: _Optional[int] = ..., values: _Optional[_Iterable[float]] = ...) -> None: ...

class WindowScore(_message.Message):
    __slots__ = ("seq", "t_start", "t_end", "if_score", "ae_score", "flagged")
    SEQ_FIELD_NUMBER: _ClassVar[int]
    T_START_FIELD_NUMBER: _ClassVar[int]
    T_END_FIELD_NUMBER: _ClassVar[int]
    IF_SCORE_FIELD_NUMBER: _ClassVar[int]
    AE_SCORE_FIELD_NUMBER: _ClassVar[int]
    FLAGGED_FIELD_NUMBER: _ClassVar[int]
    seq: int
    t_start: float
    t_end: float
    if_score: float
    ae_score: float
    flagged: bool
    def __init__(self, seq: _Optional[int] = ..., t_start: _Optional[float] = ..., t_end: _Optional[float] = ..., if_score: _Optional[float] = ..., ae_score: _Optional[float] = ..., flagged: bool = ...) -> None: ...

class AnomalyEvent(_message.Message):
    __slots__ = ("id", "t_start", "t_end", "open", "peak_if", "peak_ae", "windows", "alarm_t")
    ID_FIELD_NUMBER: _ClassVar[int]
    T_START_FIELD_NUMBER: _ClassVar[int]
    T_END_FIELD_NUMBER: _ClassVar[int]
    OPEN_FIELD_NUMBER: _ClassVar[int]
    PEAK_IF_FIELD_NUMBER: _ClassVar[int]
    PEAK_AE_FIELD_NUMBER: _ClassVar[int]
    WINDOWS_FIELD_NUMBER: _ClassVar[int]
    ALARM_T_FIELD_NUMBER: _ClassVar[int]
    id: int
    t_start: float
    t_end: float
    open: bool
    peak_if: float
    peak_ae: float
    windows: int
    alarm_t: float
    def __init__(self, id: _Optional[int] = ..., t_start: _Optional[float] = ..., t_end: _Optional[float] = ..., open: bool = ..., peak_if: _Optional[float] = ..., peak_ae: _Optional[float] = ..., windows: _Optional[int] = ..., alarm_t: _Optional[float] = ...) -> None: ...

class Status(_message.Message):
    __slots__ = ("packets", "parse_errors", "frames", "windows_scored", "windows_skipped", "events_total", "events_open", "last_frame_t", "score_errors")
    PACKETS_FIELD_NUMBER: _ClassVar[int]
    PARSE_ERRORS_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    WINDOWS_SCORED_FIELD_NUMBER: _ClassVar[int]
    WINDOWS_SKIPPED_FIELD_NUMBER: _ClassVar[int]
    EVENTS_TOTAL_FIELD_NUMBER: _ClassVar[int]
    EVENTS_OPEN_FIELD_NUMBER: _ClassVar[int]
    LAST_FRAME_T_FIELD_NUMBER: _ClassVar[int]
    SCORE_ERRORS_FIELD_NUMBER: _ClassVar[int]
    packets: int
    parse_errors: int
    frames: int
    windows_scored: int
    windows_skipped: int
    events_total: int
    events_open: int
    last_frame_t: float
    score_errors: int
    def __init__(self, packets: _Optional[int] = ..., parse_errors: _Optional[int] = ..., frames: _Optional[int] = ..., windows_scored: _Optional[int] = ..., windows_skipped: _Optional[int] = ..., events_total: _Optional[int] = ..., events_open: _Optional[int] = ..., last_frame_t: _Optional[float] = ..., score_errors: _Optional[int] = ...) -> None: ...

class EventLog(_message.Message):
    __slots__ = ("status", "events", "recent_scores")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    RECENT_SCORES_FIELD_NUMBER: _ClassVar[int]
    status: Status
    events: _containers.RepeatedCompositeFieldContainer[AnomalyEvent]
    recent_scores: _containers.RepeatedCompositeFieldContainer[WindowScore]
    def __init__(self, status: _Optional[_Union[Status, _Mapping]] = ..., events: _Optional[_Iterable[_Union[AnomalyEvent, _Mapping]]] = ..., recent_scores: _Optional[_Iterable[_Union[WindowScore, _Mapping]]] = ...) -> None: ...
