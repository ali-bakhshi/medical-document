from setuptools import setup, find_packages

setup(
    name="medical-doc-summarization",
    version="1.0.0",
    description="AI-powered medical document extraction and summarization",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "fastapi>=0.109.0",
        "uvicorn>=0.27.0",
        "pydantic>=2.5.3",
        "azure-identity>=1.15.0",
        "azure-storage-blob>=12.19.0",
        "azure-ai-documentintelligence>=1.0.0",
        "openai>=1.10.0",
        "langchain>=0.1.0",
        "pandas>=2.1.4",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.4",
            "pytest-asyncio>=0.23.3",
            "pytest-cov>=4.1.0",
            "black>=23.12.1",
            "pylint>=3.0.3",
            "mypy>=1.8.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "med-doc-api=src.api.main:main",
        ],
    },
)