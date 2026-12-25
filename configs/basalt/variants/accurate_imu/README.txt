config.json: official_euroc_ds/euroc_config.json for a stereo rig whose IMU
is far better than EuRoC's (accelerometer 0.001 m/s^2/sqrt(Hz), gyroscope
2e-5 rad/s/sqrt(Hz) and below) and that stands still for the first 0.5 s:

- "config.vio_lm_lambda_initial" 1e-8 (from 1e-4) and "vio_lm_lambda_min"
  1e-12 (from 1e-6): the damping scales with the normal equations' diagonal,
  which such an IMU makes about 200 times larger. The default damping then
  holds back the motion the images ask for, and five iterations stop far
  from the solution.
- "config.vio_double_precision" true: float loses what is left.
- "config.vio_init_accel_average_s" 0.5: the first roll and pitch from the
  mean over 0.5 s at rest, not from one sample.

Measured on three simulated drone flights over a city (RobotNativeEngine
example 165; stereo 640x480 at 20 Hz, IMU 200 Hz, 130 s each, mean position
error of the VIO without loop closure or alignment):

  calibration with EuRoC's IMU noise, euroc_config.json    0.31 m
  calibration with the IMU's own noise, euroc_config.json  6.25 m
  the same with bias walks to match                        1.55 m
  the same, this config without the averaged start         0.32 m
  the same, this config                                    0.21 m
