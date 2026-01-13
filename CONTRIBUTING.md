# Contributing Guidelines

Thank you for your interest in contributing to this project. This document provides guidelines and instructions for contributing.

---

## Getting Started

1. Fork the repository
2. Clone your fork locally
3. Create a new branch for your feature or fix
4. Make your changes
5. Submit a pull request

---

## Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/chest-xray-classification.git
cd chest-xray-classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Code Standards

### Python Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and concise

### Commit Messages

- Use present tense ("Add feature" not "Added feature")
- Keep the first line under 50 characters
- Reference issues when applicable

Example:
```
Add data augmentation transforms

- Implement random rotation
- Add horizontal flip
- Include color jitter for robustness

Closes #12
```

---

## Pull Request Process

1. Update documentation if needed
2. Add tests for new functionality
3. Ensure all tests pass
4. Update the README if applicable
5. Request review from maintainers

---

## Reporting Issues

When reporting issues, please include:

- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, GPU)
- Relevant error messages or logs

---

## Feature Requests

Feature requests are welcome. Please provide:

- Clear description of the proposed feature
- Use case and motivation
- Any relevant examples or references

---

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help others learn and grow
