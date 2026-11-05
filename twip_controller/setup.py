import os

from setuptools import find_packages, setup

package_name = 'twip_controller'


def policy_data_files():
    """Install everything under policy/ (e.g. whole training run folders with checkpoints/ and
    params/), keeping the directory layout; the node resolves its `checkpoint` parameter
    relative to share/twip_controller/policy."""
    entries = []
    for root, _, files in os.walk('policy'):
        files = [os.path.join(root, f) for f in files if f != '.gitkeep']
        if files:
            entries.append((os.path.join('share', package_name, root), files))
    return entries


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        *policy_data_files(),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='legion5',
    maintainer_email='ksementilli@hotmail.ca',
    description='RL policy inference for the Twip robot: /imu + /body_states + /joint_states + /cmd_vel -> /joint_commands.',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'twip_policy = twip_controller.policy_node:main',
        ],
    },
)
