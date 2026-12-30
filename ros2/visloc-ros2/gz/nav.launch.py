"""Nav2 in Gazebo on visloc-rs's real robot nodes (docs/navigation.md).

    ros2 launch ros2/visloc-ros2/gz/nav.launch.py world:=runs/gz_nav/world/apartment.sdf \
        map:=runs/gz_nav/map nodes:=ros2/visloc-ros2/target/release

Starts Gazebo (headless, rendering on the CPU is fine: Nav2 runs on
simulation time), the ros_gz bridge (`bridge.yaml`), `visloc_vio_node` on the
stereo pair and IMU (`odom -> imu_link`), `visloc_map_localize_node` on the
left camera against the saved map (`map -> odom`), a static `imu_link ->
base_link`, Nav2's map_server on the map's `occupancy.yaml`, and Nav2's
navigation servers (`nav2_params.yaml`). No AMCL and no wheel odometry: the
robot's odometry is the VIO, its localization visloc's.

Arguments: world, map (a `--save-map` directory with `occupancy.yaml`),
nodes (directory of the visloc ROS 2 binaries), calibration (Basalt
calibration of the rig; default `calibration.json` next to the world),
config (Basalt VIO config), params_file, log_level (Nav2's), camera_suffix
(`image` to read through `camera_blackout.py`), lost_min_observations and
lost_max_speed (`visloc_vio_node`'s lost-tracking monitor; 0 is off),
wheel_odom (e.g. `/wheel_odom`, the diff drive's odometry: with the monitor
on, the VIO's outputs carry on with it through lost tracking instead of
stopping), degeneracy_bound and uncertainty_bound (`visloc_vio_node`'s
vio_degeneracy, m, and vio_uncertainty, m/s, on `/diagnostics`; 0 is off),
stop_gate (true: `visloc_stop_gate_node` between Nav2 and the robot; needs
both bounds), max_metres_since_fix (the gate also stops the robot this far
after the last map fix; 0 is off), localize_args (more
`visloc_map_localize_node` arguments in one string, e.g.
`"--projection_radius 40 --max_hamming 90"`).
"""

import os
import shlex

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SIM = {'use_sim_time': True}


def _setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    world, map_dir, nodes = get('world'), get('map'), get('nodes')
    cam = get('camera_suffix')
    lost = ['--lost_min_observations', get('lost_min_observations'),
            '--lost_max_speed', get('lost_max_speed')]
    if get('wheel_odom'):
        lost += ['--wheel_odom_topic', get('wheel_odom')]
    for name, bound, value in (('vio_degeneracy', 'max_position_stddev_m', get('degeneracy_bound')),
                               ('vio_uncertainty', 'max_velocity_stddev_m_s', get('uncertainty_bound'))):
        if float(value) > 0:
            lost += [f'--{name}', 'true', f'--{name}_{bound}', value]
    gated = get('stop_gate').lower() == 'true'
    if gated and not (float(get('degeneracy_bound')) > 0 and float(get('uncertainty_bound')) > 0):
        raise RuntimeError('stop_gate needs degeneracy_bound and uncertainty_bound')
    calibration = get('calibration') or os.path.join(os.path.dirname(world), 'calibration.json')
    # The gate's timeout is in real time and the simulation runs several times
    # slower than that.
    gate = [ExecuteProcess(cmd=[os.path.join(nodes, 'visloc_stop_gate_node'), '--timeout_s', '5',
                                '--max_metres_since_fix', get('max_metres_since_fix')],
                           output='screen', name='visloc_stop_gate_node')] if gated else []
    return gate + [
        ExecuteProcess(cmd=['gz', 'sim', '-s', '-r', '--headless-rendering', world],
                       cwd=os.path.dirname(world), output='log', name='gazebo'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='bridge', output='log',
             remappings=[('/cmd_vel', '/cmd_vel_gated')] if gated else [],
             parameters=[{'config_file': os.path.join(HERE, 'bridge.yaml')}, SIM]),
        Node(package='tf2_ros', executable='static_transform_publisher', name='imu_to_base',
             arguments=['--z', '-0.5', '--frame-id', 'imu_link', '--child-frame-id', 'base_link'],
             parameters=[SIM]),
        ExecuteProcess(cmd=[os.path.join(nodes, 'visloc_vio_node'), '--calibration', calibration,
                            '--config', get('config'),
                            '--remap', f'left/image_raw=/cam0/{cam}',
                            '--remap', f'right/image_raw=/cam1/{cam}', '--remap', 'imu=/imu',
                            '--publish_path', 'false', *lost],
                       output='screen', name='visloc_vio_node'),
        ExecuteProcess(cmd=[os.path.join(nodes, 'visloc_map_localize_node'), '--map', map_dir,
                            '--remap', f'image=/cam0/{cam}', '--publish_map_cloud', 'false',
                            *shlex.split(get('localize_args'))],
                       output='screen', name='visloc_map_localize_node'),
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='log',
             parameters=[{'yaml_filename': os.path.join(map_dir, 'occupancy.yaml')}, SIM]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_map', output='log',
             parameters=[{'autostart': True, 'node_names': ['map_server']}, SIM]),
    ]


def generate_launch_description():
    nav2_launch = os.path.join(get_package_share_directory('nav2_bringup'), 'launch',
                               'navigation_launch.py')
    return LaunchDescription([
        DeclareLaunchArgument('world'),
        DeclareLaunchArgument('map'),
        DeclareLaunchArgument('nodes', default_value=os.path.join(REPO, 'ros2', 'visloc-ros2',
                                                                  'target', 'release')),
        DeclareLaunchArgument('calibration', default_value=''),
        DeclareLaunchArgument('config', default_value=os.path.join(
            REPO, 'configs', 'basalt', 'variants', 'official_euroc_ds', 'euroc_config.json')),
        DeclareLaunchArgument('params_file', default_value=os.path.join(HERE, 'nav2_params.yaml')),
        DeclareLaunchArgument('camera_suffix', default_value='image_raw',
                              description='the visloc nodes read /cam0/<this> and /cam1/<this> '
                                          '(image: through camera_blackout.py)'),
        DeclareLaunchArgument('lost_min_observations', default_value='0',
                              description="visloc_vio_node's lost-tracking monitor (0: off)"),
        DeclareLaunchArgument('lost_max_speed', default_value='0',
                              description="visloc_vio_node's lost-tracking speed check, m/s (0: off)"),
        DeclareLaunchArgument('wheel_odom', default_value='',
                              description="visloc_vio_node's wheel odometry through lost tracking (empty: off)"),
        DeclareLaunchArgument('degeneracy_bound', default_value='0',
                              description="visloc_vio_node's vio_degeneracy bound, m (0: off)"),
        DeclareLaunchArgument('uncertainty_bound', default_value='0',
                              description="visloc_vio_node's vio_uncertainty bound, m/s (0: off)"),
        DeclareLaunchArgument('stop_gate', default_value='false',
                              description='true: visloc_stop_gate_node between Nav2 and the robot'),
        DeclareLaunchArgument('max_metres_since_fix', default_value='0',
                              description='the gate stops this far after the last map fix, m (0: off)'),
        DeclareLaunchArgument('localize_args', default_value='',
                              description='more visloc_map_localize_node arguments, in one string'),
        DeclareLaunchArgument('log_level', default_value='info', description="Nav2's log level"),
        OpaqueFunction(function=_setup),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav2_launch),
            launch_arguments={'params_file': LaunchConfiguration('params_file'),
                              'use_sim_time': 'True', 'autostart': 'True',
                              'log_level': LaunchConfiguration('log_level')}.items()),
    ])
