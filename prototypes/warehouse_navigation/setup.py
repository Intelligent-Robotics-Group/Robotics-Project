from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'warehouse_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohammed Amir Umar',
    maintainer_email='mohammedamiru33@gmail.com',
    description='Odometry localisation, A* planning and path following for the warehouse robot',
    license='TODO: agree a licence with the group',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'navigator = warehouse_navigation.navigator_node:main',
            'odom_localisation = warehouse_navigation.odom_localisation_node:main',
            'send_goal = warehouse_navigation.send_goal:main',
        ],
    },
)
