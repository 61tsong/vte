from __future__ import annotations

from typing import Iterable

import serial


class DexterousHandController:
    FRAME_HEADER = 0x5A
    FRAME_TAIL = 0x5D
    CMD_MOTION = 0x10
    FRAME_LEN = 0x11  # 17 bytes total, including header/tail

    def __init__(self, port: str = "COM3", baud: int = 115200, timeout: float = 0.5) -> None:
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser: serial.Serial | None = None

    def open(self) -> None:
        if self._ser and self._ser.is_open:
            return
        self._ser = serial.Serial(self.port, self.baud, timeout=self.timeout)

    def close(self) -> None:
        if self._ser:
            self._ser.close()
            self._ser = None

    def __enter__(self) -> "DexterousHandController":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _clamp_angle(angle: int) -> int:
        if angle < 0:
            return 0
        if angle > 90:
            return 90
        return angle

    def _build_motion_frame(
        self,
        thumb_rot: int,
        thumb_bend: int,
        index_bend: int,
        middle_bend: int,
        ring_bend: int,
        little_bend: int,
        enable_thumb_rot: int = 1,
        enable_thumb_bend: int = 1,
        enable_index: int = 1,
        enable_middle: int = 1,
        enable_ring: int = 1,
        enable_little: int = 1,
    ) -> bytes:
        frame = bytearray(17)
        frame[0] = self.FRAME_HEADER
        frame[1] = self.CMD_MOTION
        frame[2] = self.FRAME_LEN
        frame[3] = 1 if enable_thumb_rot else 0
        frame[4] = self._clamp_angle(thumb_rot)
        frame[5] = 1 if enable_thumb_bend else 0
        frame[6] = self._clamp_angle(thumb_bend)
        frame[7] = 1 if enable_index else 0
        frame[8] = self._clamp_angle(index_bend)
        frame[9] = 1 if enable_middle else 0
        frame[10] = self._clamp_angle(middle_bend)
        frame[11] = 1 if enable_ring else 0
        frame[12] = self._clamp_angle(ring_bend)
        frame[13] = 1 if enable_little else 0
        frame[14] = self._clamp_angle(little_bend)
        checksum = sum(frame[1:15]) & 0xFF
        frame[15] = checksum
        frame[16] = self.FRAME_TAIL
        return bytes(frame)

    def _send_frame(self, frame: bytes) -> None:
        if not self._ser or not self._ser.is_open:
            raise RuntimeError("Serial port not open. Call open() first.")
        self._ser.write(frame)
        self._ser.flush()

    def set_angles(
        self,
        thumb_rot: int,
        thumb_bend: int,
        index_bend: int,
        middle_bend: int,
        ring_bend: int,
        little_bend: int,
    ) -> None:
        frame = self._build_motion_frame(
            thumb_rot,
            thumb_bend,
            index_bend,
            middle_bend,
            ring_bend,
            little_bend,
        )
        self._send_frame(frame)

    def set_joint_angles(self, angles: Iterable[int]) -> None:
        values = list(angles)
        if len(values) != 6:
            raise ValueError("angles must have length 6: [thumb_rot, thumb, index, middle, ring, little]")
        self.set_angles(*values)


# def main() -> None:
#     with DexterousHandController("COM3") as hand:
#         hand.set_joint_angles([0, 0, 0, 0, 0, 0])


# if __name__ == "__main__":
#     main()
