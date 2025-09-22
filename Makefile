.PHONY: install test verify features clean lint check help

.DEFAULT_GOAL := help

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Install dependencies
install:
	pip install -r requirements.txt

## Run tests
test:
	python tests/test_features.py

## Run feature verification and generate report
verify:
	python verify_features.py

## Run feature transformation
features:
	python src/features/build_features.py

## Delete all compiled Python files
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint using flake8
lint:
	flake8 src

## Run all checks (lint, test, verify)
check: test verify

## Show available commands
help:
	@echo "Available commands:"
	@echo "  make install   - Install Python dependencies"
	@echo "  make features  - Run feature transformation"
	@echo "  make test      - Run unit tests"
	@echo "  make verify    - Generate verification reports"
	@echo "  make lint      - Check code style with flake8"
	@echo "  make check     - Run tests and verification"
	@echo "  make clean     - Remove Python cache files"
	@echo "  make help      - Show this help message"
