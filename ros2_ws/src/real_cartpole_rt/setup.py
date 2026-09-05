from setuptools import find_packages, setup


package_name = "real_cartpole_rt"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/rt_receive_only.launch.py"]),
        (f"share/{package_name}/config", ["config/rt_receive_only.params.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ss5772",
    maintainer_email="ss5772@example.com",
    description="Real-time in-process UR5e control node (500 Hz torque / 125 Hz position).",
    license="MIT",
    entry_points={
        "console_scripts": [
            "rt_control_node = real_cartpole_rt.rt_control_node:main",
        ],
    },
)
