from setuptools import find_packages, setup


setup(
    name="roboverse",
    packages=find_packages(),
    install_requires=[
        "h5py",
        "gym",
        "trimesh",
        "scipy",
        "opencv-python-headless",
        "imageio",
        "imageio-ffmpeg",
        "zarr",
        "matplotlib",
    ],
)
