# Live mode: PX4 SITL instead of replay

The service doesn't know or care whether MAVLink comes from the replay tool
or a real autopilot - it binds a UDP socket and parses what arrives. So "live
mode" is just pointing PX4 SITL's GCS link at skysentry-core.

Status: **documented, not exercised in this repo's test loop.** The machine
this was built on has no Docker, and PX4's simulation containers are
amd64-only (emulation on Apple Silicon is painful). The replay path is the
supported demo; everything below is the standard PX4 recipe for a Linux box.

## Steps (Linux / Docker)

1. Run headless PX4 SITL (Gazebo, quadcopter):

   ```sh
   docker run --rm -it --network host jonasvautherin/px4-gazebo-headless:1.14.3
   ```

   SITL sends its GCS MAVLink stream to UDP 14550 on the host.

2. Start the service on that port (models trained beforehand):

   ```sh
   core/target/release/skysentry-core \
       --listen 0.0.0.0:14550 --http 127.0.0.1:8080 \
       --model-dir models/real \
       --python-path ml/src --python-path "$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
   ```

3. Fly something. Either QGroundControl, or MAVSDK-Python in a venv:

   ```python
   # pip install mavsdk
   import asyncio
   from mavsdk import System

   async def main() -> None:
       drone = System()
       await drone.connect(system_address="udpin://0.0.0.0:14540")
       async for state in drone.core.connection_state():
           if state.is_connected:
               break
       await drone.action.arm()
       await drone.action.takeoff()
       await asyncio.sleep(60)
       await drone.action.land()

   asyncio.run(main())
   ```

## Caveats to expect

- **Message set.** The fuser requires ATTITUDE, LOCAL_POSITION_NED,
  BATTERY_STATUS, VIBRATION and SERVO_OUTPUT_RAW before it emits frames
  (deliberately: no made-up zeros). SITL streams all five by default, but at
  its own rates; if one is missing, configure it in the pxh shell, e.g.
  `mavlink stream -u 18570 -s SERVO_OUTPUT_RAW -r 5`.
- **Frame rate.** Frames are emitted at the ATTITUDE rate. SITL's default GCS
  profile sends higher rates than the replay's 10 Hz, so windows cover less
  wall time; either lower the stream rate or retrain on captured SITL data
  (`--dump-windows` works the same way live).
- **Models are per-platform.** Models trained on the MicoAir logs will not be
  calibrated for the simulated vehicle - expect the drift-check story from
  the README. For a meaningful live demo: capture SITL windows, `skysentry-train`
  on them, then fly with faults (e.g. `param set SIM_ENGINE_FAIL 1`... or
  parameter-driven wind gusts) and watch the events.
