import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('warehouse_navigation'),
                                  'config', 'navigation.yaml')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    params_file = LaunchConfiguration('params_file')
    log_level = LaunchConfiguration('log_level')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='Use the Gazebo /clock (true in simulation)'),
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('publish_map_to_odom', default_value='true',
                              description='true: odometry-only MVP (static map->odom). '
                                          'false: a SLAM/localisation node publishes it.'),
        DeclareLaunchArgument('initial_x', default_value='0.0',
                              description='Robot start pose in the map frame (metres)'),
        DeclareLaunchArgument('initial_y', default_value='0.0'),
        DeclareLaunchArgument('initial_yaw', default_value='0.0', description='radians'),
        DeclareLaunchArgument('log_level', default_value='info'),

        Node(
            package='warehouse_navigation', executable='odom_localisation',
            name='odom_localisation', output='screen',
            parameters=[params_file, {
                'use_sim_time': use_sim_time,
                'publish_map_to_odom': ParameterValue(
                    LaunchConfiguration('publish_map_to_odom'), value_type=bool),
                'initial_pose_x': ParameterValue(LaunchConfiguration('initial_x'),
                                                 value_type=float),
                'initial_pose_y': ParameterValue(LaunchConfiguration('initial_y'),
                                                 value_type=float),
                'initial_pose_yaw': ParameterValue(LaunchConfiguration('initial_yaw'),
                                                   value_type=float),
            }],
            arguments=['--ros-args', '--log-level', log_level]),

        Node(
            package='warehouse_navigation', executable='navigator',
            name='navigator', output='screen',
            parameters=[params_file, {'use_sim_time': use_sim_time}],
            arguments=['--ros-args', '--log-level', log_level]),
    ])
