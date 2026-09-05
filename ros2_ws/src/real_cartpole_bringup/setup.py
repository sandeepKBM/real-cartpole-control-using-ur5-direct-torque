from glob import glob

from setuptools import find_packages, setup


package_name = "real_cartpole_bringup"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ss5772",
    maintainer_email="ss5772@example.com",
    description="Launch + operational-param aggregation for the UR5e cartpole flip-and-hold system (no node code).",
    license="MIT",
    # No console_scripts: this package ships launch/ and config/ only, no executables.
    entry_points={},
)
