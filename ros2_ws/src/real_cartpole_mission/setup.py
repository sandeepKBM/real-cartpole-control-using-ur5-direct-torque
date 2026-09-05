from setuptools import find_packages, setup


package_name = "real_cartpole_mission"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/mission.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ss5772",
    maintainer_email="ss5772@example.com",
    description="Mission orchestrator: flip-and-hold state machine, FlipAndHold action, operator services. No robot I/O.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "mission_orchestrator_node = real_cartpole_mission.mission_orchestrator_node:main",
        ],
    },
)
