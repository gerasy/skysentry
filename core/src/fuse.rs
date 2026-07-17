//! Fuse multi-rate MAVLink messages into fixed-layout frames.
//!
//! Telemetry channels arrive at different rates (attitude ~10 Hz, battery
//! ~1 Hz, ...). The fuser keeps the latest value per channel and emits one
//! frame per ATTITUDE message - the highest-rate, most anomaly-relevant
//! stream drives the clock; everything else is sample-and-hold. This mirrors
//! what the replay side (and a real GCS link) actually provides: the newest
//! known value of each channel at a given instant.

use crate::NUM_CHANNELS;
use crate::pb::Channel;
use mavlink::dialects::common::MavMessage;

/// One fused telemetry frame at attitude rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// Flight time in seconds, from ATTITUDE.time_boot_ms.
    pub t: f64,
    /// Channel values in `Channel` order.
    pub values: [f32; NUM_CHANNELS],
}

/// Message groups that must all have reported at least once before frames are
/// emitted, so early frames never contain made-up zeros.
const GROUP_ATTITUDE: u8 = 1 << 0;
const GROUP_POSITION: u8 = 1 << 1;
const GROUP_BATTERY: u8 = 1 << 2;
const GROUP_VIBRATION: u8 = 1 << 3;
const GROUP_MOTORS: u8 = 1 << 4;
const ALL_GROUPS: u8 =
    GROUP_ATTITUDE | GROUP_POSITION | GROUP_BATTERY | GROUP_VIBRATION | GROUP_MOTORS;

#[derive(Debug, Default)]
pub struct FrameFuser {
    latest: [f32; NUM_CHANNELS],
    seen: u8,
}

impl FrameFuser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// True once every message group has reported at least once.
    #[must_use]
    pub fn warmed_up(&self) -> bool {
        self.seen == ALL_GROUPS
    }

    fn set(&mut self, ch: Channel, v: f32) {
        self.latest[ch as usize] = v;
    }

    /// Feed one MAVLink message; returns a frame when the message is an
    /// ATTITUDE and the fuser is warmed up.
    pub fn handle(&mut self, msg: &MavMessage) -> Option<Frame> {
        match msg {
            MavMessage::ATTITUDE(d) => {
                self.set(Channel::Roll, d.roll);
                self.set(Channel::Pitch, d.pitch);
                self.set(Channel::RollRate, d.rollspeed);
                self.set(Channel::PitchRate, d.pitchspeed);
                self.set(Channel::YawRate, d.yawspeed);
                self.seen |= GROUP_ATTITUDE;
                self.warmed_up().then(|| Frame {
                    t: f64::from(d.time_boot_ms) / 1e3,
                    values: self.latest,
                })
            }
            MavMessage::LOCAL_POSITION_NED(d) => {
                self.set(Channel::Vx, d.vx);
                self.set(Channel::Vy, d.vy);
                self.set(Channel::Vz, d.vz);
                self.seen |= GROUP_POSITION;
                None
            }
            MavMessage::BATTERY_STATUS(d) => {
                // Cells report millivolts; 0xFFFF marks an unused slot. The
                // replay side packs total voltage into cell 0.
                let mv: u32 = d
                    .voltages
                    .iter()
                    .filter(|&&v| v != u16::MAX)
                    .map(|&v| u32::from(v))
                    .sum();
                self.set(Channel::BattV, mv as f32 / 1e3);
                // current_battery is in centiamps; -1 means unknown.
                if d.current_battery >= 0 {
                    self.set(Channel::BattA, f32::from(d.current_battery) / 100.0);
                }
                self.seen |= GROUP_BATTERY;
                None
            }
            MavMessage::VIBRATION(d) => {
                self.set(Channel::VibX, d.vibration_x);
                self.set(Channel::VibY, d.vibration_y);
                self.set(Channel::VibZ, d.vibration_z);
                self.seen |= GROUP_VIBRATION;
                None
            }
            MavMessage::SERVO_OUTPUT_RAW(d) => {
                let m = [d.servo1_raw, d.servo2_raw, d.servo3_raw, d.servo4_raw];
                let (min, max) = (m.iter().min().copied(), m.iter().max().copied());
                let sum: u32 = m.iter().map(|&v| u32::from(v)).sum();
                self.set(Channel::MotorMean, sum as f32 / 4.0);
                if let (Some(lo), Some(hi)) = (min, max) {
                    self.set(Channel::MotorSpread, f32::from(hi - lo));
                }
                self.seen |= GROUP_MOTORS;
                None
            }
            _ => None, // HEARTBEAT and anything else: presence only, no data
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mavlink::dialects::common::{
        ATTITUDE_DATA, BATTERY_STATUS_DATA, LOCAL_POSITION_NED_DATA, SERVO_OUTPUT_RAW_DATA,
        VIBRATION_DATA,
    };

    fn attitude(ms: u32, roll: f32) -> MavMessage {
        MavMessage::ATTITUDE(ATTITUDE_DATA {
            time_boot_ms: ms,
            roll,
            pitch: 0.02,
            yaw: 1.0,
            rollspeed: 0.1,
            pitchspeed: -0.1,
            yawspeed: 0.05,
        })
    }

    fn full_set() -> Vec<MavMessage> {
        let mut volts = [u16::MAX; 10];
        volts[0] = 15_800;
        vec![
            MavMessage::LOCAL_POSITION_NED(LOCAL_POSITION_NED_DATA {
                time_boot_ms: 0,
                x: 1.0,
                y: 2.0,
                z: -10.0,
                vx: 0.5,
                vy: -0.5,
                vz: 0.1,
            }),
            MavMessage::BATTERY_STATUS(BATTERY_STATUS_DATA {
                current_consumed: -1,
                energy_consumed: -1,
                temperature: 32767,
                voltages: volts,
                current_battery: 1250, // 12.5 A
                id: 0,
                battery_function:
                    mavlink::dialects::common::MavBatteryFunction::MAV_BATTERY_FUNCTION_ALL,
                mavtype: mavlink::dialects::common::MavBatteryType::MAV_BATTERY_TYPE_LIPO,
                battery_remaining: 80,
            }),
            MavMessage::VIBRATION(VIBRATION_DATA {
                time_usec: 0,
                vibration_x: 0.4,
                vibration_y: 0.5,
                vibration_z: 0.6,
                clipping_0: 0,
                clipping_1: 0,
                clipping_2: 0,
            }),
            MavMessage::SERVO_OUTPUT_RAW(SERVO_OUTPUT_RAW_DATA {
                time_usec: 0,
                port: 0,
                servo1_raw: 1500,
                servo2_raw: 1520,
                servo3_raw: 1480,
                servo4_raw: 1500,
                servo5_raw: 0,
                servo6_raw: 0,
                servo7_raw: 0,
                servo8_raw: 0,
            }),
        ]
    }

    #[test]
    fn no_frames_until_all_groups_reported() {
        let mut fuser = FrameFuser::new();
        assert!(fuser.handle(&attitude(100, 0.0)).is_none());
        let msgs = full_set();
        for m in &msgs[..msgs.len() - 1] {
            assert!(fuser.handle(m).is_none());
        }
        assert!(fuser.handle(&attitude(200, 0.0)).is_none()); // motors still missing
        fuser.handle(msgs.last().unwrap());
        assert!(fuser.handle(&attitude(300, 0.0)).is_some());
    }

    #[test]
    fn frame_carries_fused_values_in_channel_order() {
        let mut fuser = FrameFuser::new();
        for m in full_set() {
            fuser.handle(&m);
        }
        let frame = fuser.handle(&attitude(2500, 0.03)).expect("warmed up");
        assert!((frame.t - 2.5).abs() < 1e-9);
        let v = frame.values;
        assert_eq!(v[Channel::Roll as usize], 0.03);
        assert_eq!(v[Channel::RollRate as usize], 0.1);
        assert_eq!(v[Channel::Vx as usize], 0.5);
        assert!((v[Channel::BattV as usize] - 15.8).abs() < 1e-4);
        assert!((v[Channel::BattA as usize] - 12.5).abs() < 1e-4);
        assert_eq!(v[Channel::VibZ as usize], 0.6);
        assert_eq!(v[Channel::MotorMean as usize], 1500.0);
        assert_eq!(v[Channel::MotorSpread as usize], 40.0);
    }

    #[test]
    fn only_attitude_triggers_frames() {
        let mut fuser = FrameFuser::new();
        for m in full_set() {
            fuser.handle(&m);
        }
        fuser.handle(&attitude(100, 0.0));
        for m in full_set() {
            assert!(fuser.handle(&m).is_none());
        }
    }
}
