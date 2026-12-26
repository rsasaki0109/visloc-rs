config.json: official_euroc_ds/euroc_config.json for a stereo rig whose IMU
is far better than EuRoC's (accelerometer 0.001 m/s^2/sqrt(Hz), gyroscope
2e-5 rad/s/sqrt(Hz) and below) and that stands still for the first 10 s, up
to the first frame. Run it with --static-hold.

- "config.vio_lm_lambda_initial" 1e-8 (from 1e-4) and "vio_lm_lambda_min"
  1e-12 (from 1e-6): the damping scales with the normal equations' diagonal,
  which such an IMU makes about 200 times larger. The default damping then
  holds back the motion the images ask for, and five iterations stop far
  from the solution.
- "config.vio_double_precision" true: float loses what is left.
- "config.vio_init_accel_average_s" 10 and "vio_init_static_bias" true: the
  first roll, pitch and biases from the mean over 10 s at rest, not the
  first two from one sample and the biases zero.
- "config.vio_init_ba_weight" 2.5e10 (from 1e1) and "vio_init_bg_weight" 1e5
  (from 1e2): that mean's precision for the
  gyroscope, 6e-6 rad/s, and 0.003 m/s^2. With 0.5 s at rest the gyroscope's
  bias is off by 3e-5 rad/s, which turns the heading by 0.4 degrees in 240 s. Upstream
  applies "ba" to the gyroscope's bias and "bg" to the accelerometer's, and
  so does this port. A robot that moves before the first frame must not use
  these: its biases start at zero and are then held there.

Measured on three simulated drone flights over a city (RobotNativeEngine
example 165; stereo 640x480 at 20 Hz, IMU 200 Hz), mean position error of the
VIO without alignment.

The tables below are with a mean over 0.5 s and "ba" 1e9.

Without loop closure, first 130 s, without the biases' weights:

  calibration with EuRoC's IMU noise, euroc_config.json    0.31 m
  calibration with the IMU's own noise, euroc_config.json  6.25 m
  the same with bias walks to match                        1.55 m
  the same, this config without the averaged start         0.32 m
  the same, this config                                    0.21 m

Other flights, 250 s (VIO alone; with its own loops in the pose graph):

  without --static-hold and the biases' weights            0.35; 0.44 m
  with both, and smaller bias walks in the calibration     0.25; 0.28 m

Another flight, 250 s, VIO alone, with a gyroscope bias walk of 1e-7 in the
calibration for the second (the simulated bias does not wander; a real one
needs more):

  0.5 s at rest, "ba" 1e9      0.47 m, heading up to 0.5 degrees off
  10 s at rest, "ba" 2.5e10    0.38 m, heading up to 0.2 degrees off
