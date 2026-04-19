"""
Setup script for ObjectVision: Research-Grade High-Density Object Segmentation
"""

from setuptools import find_packages, setup

setup(
    name="objectvision",
    version="1.0.0",
    description=(
        "A research-grade framework for high-density object segmentation "
        "using Boundary + Density Dual Attention (BDDA) and hybrid reasoning."
    ),
    author="Siddhartha Shukla",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scikit-learn>=1.3.0",
        "scikit-image>=0.21.0",
        "scipy>=1.11.0",
        "pycocotools>=2.0.7",
        "Pillow>=10.0.0",
        "tqdm>=4.65.0",
        "onnxruntime>=1.15.0",
    ],
    extras_require={
        "dev": ["pytest", "black", "flake8", "isort"],
        "notebook": ["jupyter", "ipykernel"],
    },
    entry_points={
        "console_scripts": [
            "ov-train=ObjectVision.runner.run_training:main",
            "ov-detect=ObjectVision.engine.perceiver:main",
            "ov-edge=ObjectVision.services.edge_processor:main",
        ]
    },
)
