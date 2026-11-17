import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _setup(context):
    def arg(name):
        return context.launch_configurations[name]

    here = get_package_share_directory('warehouse_navigation')
    source = arg('map_source')
    actions = []

    if source == 'static':
        map_yaml = arg('map')
        if not map_yaml:
            try:
                map_yaml = os.path.join(get_package_share_directory('turtlebot3_navigation2'),
                                        'map', 'map.yaml')
            except PackageNotFoundError:
                raise RuntimeError('map_source:=static needs map:=/path/to/map.yaml '
                                   '(turtlebot3_navigation2 is not installed)')
        if not os.path.exists(map_yaml):
            raise RuntimeError(f'Map file not found: {map_yaml}')
        actions += [
            Node(package='nav2_map_server', executable='map_server', name='map_server',
                 output='screen',
                 parameters=[{'yaml_filename': map_yaml, 'use_sim_time': True}]),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                 name='lifecycle_manager_map', output='screen',
                 parameters=[{'use_sim_time': True, 'autostart': True,
                              'node_names': ['map_server']}]),
        ]
        publish_map_to_odom = 'true'
    elif source == 'slam':
        slam_launch = os.path.join(get_package_share_directory('slam_toolbox'),
                                   'launch', 'online_async_launch.py')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch),
            launch_arguments={'use_sim_time': 'true'}.items()))
        publish_map_to_odom = 'false'
    elif source == 'external':
        publish_map_to_odom = arg('publish_map_to_odom')
    else:
        raise RuntimeError(f'map_source must be static, slam or external (got "{source}")')

    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(here, 'launch', 'navigation.launch.py')),
        launch_arguments={
            'use_sim_time': 'true',
            'params_file': arg('params_file') or os.path.join(here, 'config',
                                                              'navigation.yaml'),
            'publish_map_to_odom': publish_map_to_odom,
            'initial_x': arg('initial_x'),
            'initial_y': arg('initial_y'),
            'initial_yaw': arg('initial_yaw'),
        }.items()))

    if arg('rviz').lower() == 'true':
        actions.append(Node(package='rviz2', executable='rviz2', name='rviz2', output='log',
                            arguments=['-d', os.path.join(here, 'config', 'navigation.rviz')],
                            parameters=[{'use_sim_time': True}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map_source', default_value='static',
                              description='static | slam | external'),
        DeclareLaunchArgument('map', default_value='',
                              description='map yaml for map_source:=static'),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('publish_map_to_odom', default_value='true',
                              description='only used with map_source:=external'),
        DeclareLaunchArgument('initial_x', default_value='0.0'),
        DeclareLaunchArgument('initial_y', default_value='0.0'),
        DeclareLaunchArgument('initial_yaw', default_value='0.0'),
        DeclareLaunchArgument('rviz', default_value='true'),
        OpaqueFunction(function=_setup),
    ])
