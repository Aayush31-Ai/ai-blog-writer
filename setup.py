"""
Setup configuration for the research package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()


with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = f.read().splitlines()


setup(
    name="ai-blog-writer",
    version="1.0.0",
    author="AI Blog Writer",
    author_email="contact@ai-blog-writer.com",
    description="A comprehensive tool for researching and writing technical blog posts",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ai-blog-writer",
    packages=find_packages(exclude=["tests"]),
    install_requires=requirements,
    python_requires=">=3.8",
    entry_points={
        "console_scripts": [
            "ai-blog-writer=research.main:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Internet :: WWW/HTTP :: Indexing/Search",
        "Topic :: Software Development :: Documentation",
    ],
    keywords=["blog", "writing", "ai", "research", "markdown", "pdf", "documentation"],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/ai-blog-writer/issues",
        "Source": "https://github.com/yourusername/ai-blog-writer",
    },
)
